"""Resumable CPU-only cross-validation and final refits.

Uses the original hospital split. The original GPU training workflow and
checkpoints are independent, and held-out test images are never evaluated.
"""
import argparse
import fcntl
import json
import math
import os
import signal
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import sklearn
import torch
import torchvision
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from cpu_plan import CANDIDATES, FOLDS, SEED, digest, make_folds, read_rows, select_candidate
from train import create_model, run_epoch, seed_epoch, cpu_weights
from preprocess_dataset import MEAN, STD
from workflow import MODELS, MANIFEST_SHA, atomic_write, candidates, latest_checkpoint, save_checkpoint, sha256, write_json

STOP = False

def request_stop(*_):
    global STOP
    STOP = True
    print("Stop requested; finishing the current epoch if possible.", flush=True)

class Images(Dataset):
    def __init__(self, root, rows, augment):
        self.root, self.rows = Path(root), rows
        ops = [transforms.Resize((224, 224), antialias=True)]
        if augment:
            ops += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
                    transforms.ColorJitter(brightness=.1, contrast=.1)]
        self.transform = transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        with Image.open(self.root / r["path"]) as image:
            x = self.transform(image.convert("RGB"))
        return x, r["label"]

def make_loaders(root, fit, val, batch):
    generator = torch.Generator().manual_seed(SEED)
    train = DataLoader(Images(root, fit, True), batch_size=batch, shuffle=True, generator=generator, num_workers=0)
    valid = DataLoader(Images(root, val, False), batch_size=batch, shuffle=False, num_workers=0)
    count = Counter(r["label"] for r in fit)
    weights = torch.tensor([len(fit) / (2 * count[i]) for i in (0, 1)], dtype=torch.float32)
    return train, valid, weights

def validate_checkpoint(state, signature, max_epochs):
    if state.get("signature") != signature:
        raise ValueError("Experiment/checkpoint configuration mismatch")
    if not 1 <= state["epoch"] <= max_epochs or len(state["history"]) != state["epoch"]:
        raise ValueError("Invalid checkpoint history")
    required = {"model", "optimizer", "scheduler", "best_weights", "best_val_loss", "best_val_auc",
                "best_epoch", "bad_epochs", "complete"}
    if not required.issubset(state):
        raise ValueError("Incomplete checkpoint")

def run_job(args, common, name, candidate, run_id, fit, val, export=False):
    root, data = Path(args.output), Path(args.data)
    job = root / "jobs" / run_id
    job.mkdir(parents=True, exist_ok=True)
    config = {**common, "model": name, "candidate": candidate, "run_id": run_id,
              "fit_digest": digest(fit), "validation_digest": digest(val)}
    signature = digest(config)
    done_file = job / "result.json"
    export_path = root / "exports" / f"{name}.pt"
    if done_file.exists():
        done = json.loads(done_file.read_text())
        if done["signature"] != signature or not done["complete"]:
            raise ValueError(f"Incompatible result: {run_id}")
        if not export or (export_path.is_file() and sha256(export_path) == done.get("weights_sha256")):
            print(f"{run_id}: complete; skipping", flush=True)
            return done
        print(f"{run_id}: export missing or damaged, recovering from final checkpoint", flush=True)
    state = latest_checkpoint(job, lambda p: torch.load(p, map_location="cpu", weights_only=True),
                              lambda s: validate_checkpoint(s, signature, args.max_epochs))
    if done_file.exists() and state is None:
        raise RuntimeError("Completed final checkpoint is missing; cannot restore export")
    train, valid, weights = make_loaders(data, fit, val, args.batch_size)
    device = torch.device("cpu")
    seed_epoch(SEED)
    model = create_model(name, pretrained=state is None).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CANDIDATES[candidate]["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=5)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    criterion = nn.CrossEntropyLoss(weight=weights)
    history, best_weights, best_loss, best_auc, best_epoch, bad, start = [], None, float("inf"), -1., 0, 0, 1
    completed = False
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best_weights = state["history"], state["best_weights"]
        best_loss, best_auc, best_epoch = state["best_val_loss"], state["best_val_auc"], state["best_epoch"]
        bad, start, completed = state["bad_epochs"], state["epoch"] + 1, state["complete"]
        print(f"{run_id}: resuming after epoch {state['epoch']}", flush=True)
    del state
    if not completed:
        for epoch in range(start, args.max_epochs + 1):
            if STOP:
                return None
            began = time.monotonic()
            seed_epoch(SEED + epoch)
            train.generator.manual_seed(SEED + epoch)
            t = run_epoch(model, train, criterion, device, optimizer, scaler)
            v = run_epoch(model, valid, criterion, device)
            if not all(math.isfinite(x) for x in (*t.values(), *v.values())):
                raise RuntimeError("Non-finite training metrics")
            scheduler.step(v["loss"])
            if v["loss"] < best_loss:
                best_loss, best_auc, best_epoch, bad = v["loss"], v["auc"], epoch, 0
                best_weights = cpu_weights(model)
            else:
                bad += 1
            completed = epoch == args.max_epochs or bad >= args.patience
            history.append({"epoch": epoch, "train": t, "validation": v,
                            "lr": optimizer.param_groups[0]["lr"],
                            "epoch_seconds_before_save": time.monotonic() - began})
            state = {"signature": signature, "epoch": epoch, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "best_weights": best_weights, "best_val_loss": best_loss,
                     "best_val_auc": best_auc, "best_epoch": best_epoch, "bad_epochs": bad,
                     "history": history, "complete": completed}
            save_checkpoint(job, state, torch.save)
            del state
            write_json(job / "history.json", history)
            write_json(root / "progress.json", {"status": "running", "job": run_id, "epoch": epoch,
                       "max_epochs": args.max_epochs, "best_epoch": best_epoch,
                       "best_validation_loss": best_loss, "best_validation_auc": best_auc,
                       "epoch_seconds": time.monotonic() - began})
            print(f"{run_id} epoch {epoch}/{args.max_epochs} "
                  f"val_loss={v['loss']:.5f} val_auc={v['auc']:.4f} "
                  f"elapsed={time.monotonic()-began:.1f}s", flush=True)
            if completed:
                break
    if not completed:
        return None
    result = {"signature": signature, "complete": True, "run_id": run_id, "config": config,
              "epochs": len(history), "best_epoch": best_epoch, "best_val_loss": best_loss,
              "best_val_auc": best_auc, "history": history}
    if export:
        atomic_write(export_path, lambda f: torch.save(best_weights, f))
        result["weights_sha256"] = sha256(export_path)
    write_json(done_file, result)
    # Cross-validation weights are not deployment models. Keep their full metrics,
    # but reclaim disk only after the result is durably written. Final weights and
    # their two recovery checkpoints are retained.
    if not export:
        for p in candidates(job):
            p.unlink()
    print(f"{run_id}: complete (best epoch {best_epoch})", flush=True)
    return result

def experiment(args):
    if args.max_epochs < 1 or args.max_epochs > 9999 or args.patience < 1 or args.batch_size < 2 or args.threads < 1:
        raise ValueError("Invalid configuration")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit, validation = read_rows(args.data)
        folds = make_folds(fit)
        common = {"manifest_sha256": MANIFEST_SHA, "seed": SEED, "max_epochs": args.max_epochs,
                  "patience": args.patience, "batch_size": args.batch_size, "device": "cpu",
                  "optimizer": "Adam", "scheduler": "ReduceLROnPlateau", "selection": "min validation loss",
                  "folds": FOLDS, "candidates": CANDIDATES,
                  "versions": {"torch": str(torch.__version__), "torchvision": torchvision.__version__,
                               "numpy": np.__version__, "sklearn": sklearn.__version__,
                               "pillow": Image.__version__},
                  "code": {n: sha256(Path(__file__).parent / n) for n in
                           ("cpu_experiment.py", "cpu_plan.py", "train.py", "workflow.py", "preprocess_dataset.py")}}
        manifest = root / "experiment.json"
        plan = {**common, "fit_count": len(fit), "validation_count": len(validation),
                "jobs_total": len(MODELS) * (len(CANDIDATES) * FOLDS + 1),
                "notes": "Held-out 174 images excluded. Image-level CV; patient overlap unverified."}
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise RuntimeError("Existing experiment differs; use a new output directory, not overwrite.")
        write_json(manifest, plan)
        status = {"status": "running", "jobs_completed": 0, "jobs_total": plan["jobs_total"], "models": {}}
        write_json(root / "status.json", status)
        for name in MODELS:
            if STOP:
                break
            results = {c: [] for c in CANDIDATES}
            for candidate in CANDIDATES:
                for i, (a, b) in enumerate(folds, 1):
                    if STOP:
                        break
                    r = run_job(args, common, name, candidate, f"{name}/{candidate}/fold-{i}", a, b)
                    if r is None:
                        break
                    results[candidate].append(r)
                    status["jobs_completed"] += 1
                    write_json(root / "status.json", status)
                if STOP:
                    break
            if STOP:
                break
            winner, scores = select_candidate(results)
            result = run_job(args, common, name, winner, f"{name}/final", fit, validation, export=True)
            if result is None:
                break
            status["jobs_completed"] += 1
            status["models"][name] = {"selected_candidate": winner, "cross_validation": scores,
                                      "validation_auc": result["best_val_auc"],
                                      "validation_loss": result["best_val_loss"],
                                      "best_epoch": result["best_epoch"], "epochs": result["epochs"],
                                      "weights_sha256": result["weights_sha256"]}
            write_json(root / "status.json", status)
        status["status"] = "complete" if status["jobs_completed"] == status["jobs_total"] else "paused"
        write_json(root / "status.json", status)
        print(json.dumps(status, indent=2), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    a = p.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    experiment(a)
