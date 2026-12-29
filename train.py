"""Fine-tune three pretrained classifiers across resumable GPU sessions."""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torchvision import models

from preprocess_dataset import build_loaders
from workflow import Budget, MANIFEST_SHA, MODELS, latest_checkpoint, save_checkpoint, sha256, write_json

SEED = 42
SCHEMA = 1

def seed_epoch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def create_model(name, pretrained=True):
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, 2)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    else:
        raise ValueError(name)
    return m

def cpu_weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total, denom, correct, n = 0.0, 0.0, 0, 0
    probs, labels = [], []
    amp = device.type == "cuda"
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.float16 if amp else torch.bfloat16):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            batch_weight = criterion.weight[y].sum().item()
            total += loss.item() * batch_weight
            denom += batch_weight
            correct += (logits.argmax(1) == y).sum().item()
            n += y.numel()
            if not training:
                probs.extend(logits.detach().float().softmax(1)[:, 1].cpu().tolist())
                labels.extend(y.cpu().tolist())
    out = {"loss": total / denom, "accuracy": correct / n}
    if not training:
        out["auc"] = float(roc_auc_score(labels, probs))
    return out

def validate_state(state, name, config):
    if state.get("schema") != SCHEMA or state.get("model_name") != name or state.get("config") != config:
        raise ValueError("Incompatible model, data or training configuration; use a new checkpoint directory for a fresh experiment")
    if not 1 <= state["epoch"] <= config["max_epochs"] or len(state["history"]) != state["epoch"]:
        raise ValueError("Invalid checkpoint history")
    for key in ("model", "optimizer", "scheduler", "scaler", "best_weights", "best_auc", "best_epoch", "bad_epochs", "complete"):
        if key not in state:
            raise ValueError(f"Missing {key}")

def checkpoint_for(root, name, config):
    return latest_checkpoint(root / name,
        lambda p: torch.load(p, map_location="cpu", weights_only=True),
        lambda s: validate_state(s, name, config))

def summary(state):
    if state is None:
        return {"status": "pending", "epoch": 0}
    return {"status": "complete" if state["complete"] else "in progress",
            "epoch": state["epoch"], "best_epoch": state["best_epoch"],
            "best_validation_auc": state["best_auc"]}

def train_session(args):
    root, data = Path(args.checkpoints), Path(args.data)
    if sha256(data / "manifest.csv") != MANIFEST_SHA:
        raise RuntimeError("Dataset manifest does not match the verified original split. Run setup_data.py first.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. Enable a GPU accelerator before running training.")
    if args.max_epochs < 1 or args.patience < 1 or args.lr <= 0 or args.batch_size < 2:
        raise ValueError("Invalid training parameters")
    device = torch.device(args.device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    root.mkdir(parents=True, exist_ok=True)
    config = {"seed": SEED, "manifest_sha256": MANIFEST_SHA, "max_epochs": args.max_epochs,
              "batch_size": args.batch_size, "lr": args.lr, "patience": args.patience,
              "weight_decay": 0.01, "amp": device.type == "cuda", "pipeline_sha256": {name: sha256(Path(__file__).parent / name) for name in ("train.py", "preprocess_dataset.py", "workflow.py")}, "torch_version": str(torch.__version__),
              "torchvision_version": str(__import__("torchvision").__version__)}
    budget = Budget(args.epochs_per_session, args.max_minutes)
    loaders, weights = build_loaders(data, args.batch_size)
    # Read one checkpoint at a time to limit RAM use.
    status = {}
    for name in MODELS:
        state = checkpoint_for(root, name, config)
        status[name] = summary(state)
        del state
    write_json(root / "status.json", status)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    for index, name in enumerate(MODELS):
        if status[name]["status"] == "complete":
            print(f"{name}: already complete; skipping", flush=True)
            continue
        if not budget.can_start():
            break
        state = checkpoint_for(root, name, config)
        seed_epoch(SEED + index * 1000)
        model = create_model(name, pretrained=state is None).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=2)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        history, best_weights, best_auc, best_epoch, bad_epochs, start = [], None, -1., 0, 0, 1
        if state:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            history, best_weights, best_auc = state["history"], state["best_weights"], state["best_auc"]
            best_epoch, bad_epochs, start = state["best_epoch"], state["bad_epochs"], state["epoch"] + 1
            print(f"{name}: resuming at epoch {start}", flush=True)
        del state
        for epoch in range(start, args.max_epochs + 1):
            if not budget.can_start():
                break
            begin = time.monotonic()
            seed = SEED + index * 1000 + epoch
            seed_epoch(seed)
            loaders["train"].generator.manual_seed(seed)
            train = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler)
            val = run_epoch(model, loaders["val"], criterion, device)
            if not all(math.isfinite(v) for v in (*train.values(), *val.values())):
                raise RuntimeError("Non-finite metrics")
            scheduler.step(val["loss"])
            if val["auc"] > best_auc:
                best_auc, best_epoch, bad_epochs = val["auc"], epoch, 0
                best_weights = cpu_weights(model)
            else:
                bad_epochs += 1
            history.append({"epoch": epoch, "train": train, "validation": val,
                            "lr": optimizer.param_groups[0]["lr"]})
            complete = epoch == args.max_epochs or bad_epochs >= args.patience
            state = {"schema": SCHEMA, "model_name": name, "config": config, "epoch": epoch,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                     "history": history, "best_weights": best_weights, "best_auc": best_auc,
                     "best_epoch": best_epoch, "bad_epochs": bad_epochs, "complete": complete}
            path = save_checkpoint(root / name, state, torch.save)
            status[name] = summary(state)
            write_json(root / "status.json", status)
            write_json(root / name / "history.json", history)
            budget.finished_epoch(time.monotonic() - begin)
            print(f"{name} epoch {epoch}/{args.max_epochs}: val_auc={val['auc']:.4f}, saved {path}", flush=True)
            del state
            if complete:
                break
        del model, optimizer, scheduler, scaler, best_weights
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if status[name]["status"] != "complete":
            break
    done = all(s["status"] == "complete" for s in status.values())
    print("ALL MODELS COMPLETE" if done else "SESSION SAVED: rerun with the same checkpoint directory", flush=True)
    print(status, flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="prepared_dataset")
    p.add_argument("--checkpoints", default="checkpoints")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--epochs-per-session", type=int, default=5)
    p.add_argument("--max-minutes", type=float, default=60)
    p.add_argument("--max-epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=16)
    train_session(p.parse_args())
