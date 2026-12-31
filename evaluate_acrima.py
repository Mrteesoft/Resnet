"""External-only evaluation with the original frozen RIM-ONE DL protocol."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from acrima_data import EXPECTED, stage_acrima
from ensemble_metrics import (SENSITIVITY_TARGET, bootstrap_ci, metrics, roc_points, soft_vote)
from evaluate_ensemble import EvalImages, NAMES, provenance, predictions_json
from train import create_model
from workflow import MODELS, MANIFEST_SHA, atomic_write, sha256, write_json

SOURCE = "https://www.kaggle.com/datasets/toaharahmanratul/acrima-dataset"
ORIGINAL_SOURCE = "https://figshare.com/s/c2d31f850af14c5b5232"
# Digest of sorted image manifest (filenames, labels, file-byte hashes),
# verified from the user-provided 705-image mirror. ZIP container metadata
# may vary without changing the actual image set.
EXPECTED_IMAGE_SET_SHA256 = "5c78ebe614657499ca0ec6a0a47bb0464b641350fb6ef2c898510986f8a24162"
REFERENCE = "Diaz-Pinto et al. (2019), doi:10.1186/s12938-019-0649-y"

def original_lock(args):
    exp = Path(args.experiment)
    internal = exp / "evaluation"
    calibration, test = internal / "calibration.json", internal / "test_report.json"
    cal = json.loads(calibration.read_text())
    tested = json.loads(test.read_text())
    protocol = provenance(args)
    lock = {"protocol": protocol, "calibration_sha256": sha256(calibration)}
    if cal["protocol"] != protocol or tested["lock"] != lock:
        raise RuntimeError("Original model/evaluation lock changed")
    if json.loads((internal / "test_started.json").read_text()) != lock:
        raise RuntimeError("Original internal test lock mismatch")
    if set(tested["test"]) != set(NAMES):
        raise RuntimeError("Missing original internal test metrics")
    for name in NAMES:
        v = cal["validation"][name]
        t = cal["thresholds"][name]
        if (not 0 <= t <= 1 or t != v["threshold"]
                or v["sensitivity"] < SENSITIVITY_TARGET
                or tested["test"][name]["threshold"] != t):
            raise RuntimeError("Invalid original frozen threshold")
    if sha256(Path(args.data) / "manifest.csv") != MANIFEST_SHA:
        raise RuntimeError("Original RIM-ONE manifest changed")
    return cal, {"original_lock": lock, "rim_one_test_report_sha256": sha256(test),
                 "source_url": SOURCE, "original_source_url": ORIGINAL_SOURCE,
                 "source_reference": REFERENCE, "mirror_license": "unknown; verify original research-use terms",
                 "expected_image_set_sha256": EXPECTED_IMAGE_SET_SHA256,
                 "source_archive_sha256": sha256(args.archive),
                 "expected_class_counts": EXPECTED,
                 "external_code_sha256": {
                     filename: sha256(Path(__file__).parent / filename)
                     for filename in ("acrima_data.py", "evaluate_acrima.py")}}

def score(args, directory, rows, protocol):
    loader = DataLoader(EvalImages(directory, rows), batch_size=16,
                        shuffle=False, num_workers=0)
    y = np.array([int(r["label"] == "glaucoma") for r in rows])
    predictions = {}
    for name in MODELS:
        print(f"Scoring ACRIMA with {name}...", flush=True)
        weights = Path(args.experiment) / "exports" / f"{name}.pt"
        if sha256(weights) != protocol["weight_sha256"][name]:
            raise RuntimeError(f"Checkpoint checksum mismatch: {name}")
        model = create_model(name, pretrained=False)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.eval()
        probs, seen = [], []
        with torch.inference_mode():
            for x, labels in loader:
                probs.extend(model(x).float().softmax(1)[:, 1].tolist())
                seen.extend(labels.tolist())
        if not np.array_equal(seen, y):
            raise RuntimeError("External image order mismatch")
        predictions[name] = np.asarray(probs, dtype=float)
        del model
    predictions["ensemble"] = soft_vote([predictions[name] for name in MODELS])
    return y, predictions

def display(report):
    print(json.dumps({name: {k: v for k, v in r.items() if k not in ("ci95", "roc_curve")}
                      for name, r in report["external_test"].items()}, indent=2), flush=True)

def evaluate(args, out):
    cal, lock = original_lock(args)
    marker, done = out / "external_started.json", out / "external_report.json"
    if done.exists():
        report = json.loads(done.read_text())
        if report["lock"] != lock or json.loads(marker.read_text()) != lock:
            raise RuntimeError("Existing ACRIMA evaluation has a different lock")
        print("External evaluation already complete; returning saved results.", flush=True)
        display(report)
        return
    if marker.exists() and json.loads(marker.read_text()) != lock:
        raise RuntimeError("External evaluation already started with a different protocol")
    with (Path(args.data) / "manifest.csv").open(newline="") as f:
        rim_rows = list(csv.DictReader(f))
    if len(rim_rows) != 485:
        raise RuntimeError("Unexpected number of RIM-ONE images in locked manifest")
    with tempfile.TemporaryDirectory(prefix="acrima-", dir=out) as directory:
        print("Checking ACRIMA labels/counts and exact file/pixel overlap...", flush=True)
        rows = stage_acrima(args.archive, directory, rim_rows)
        image_digest = hashlib.sha256(
            json.dumps([{k: r[k] for k in ("destination", "label", "sha256")} for r in rows],
                       sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if image_digest != EXPECTED_IMAGE_SET_SHA256:
            raise RuntimeError("ACRIMA image set differs from the audited 705-image archive")
        if sha256(args.archive) != lock["source_archive_sha256"]:
            raise RuntimeError("ACRIMA archive changed during audit")
        print(f"Verified {len(rows)} images: {EXPECTED}", flush=True)
        write_json(marker, lock)
        write_json(out / "acrima_manifest.json", rows)
        y, predictions = score(args, directory, rows, cal["protocol"])
        reports = {}
        for name in NAMES:
            print(f"Computing fixed-threshold metrics and confidence intervals: {name}", flush=True)
            t = cal["thresholds"][name]
            reports[name] = metrics(y, predictions[name], t)
            reports[name]["ci95"] = bootstrap_ci(y, predictions[name], t)
            reports[name]["roc_curve"] = roc_points(y, predictions[name])
        write_json(out / "external_predictions.json", predictions_json(rows, y, predictions))
        def write_csv(f):
            import io
            buf = io.StringIO(newline="")
            keys = ("threshold", "n", "accuracy", "sensitivity", "specificity",
                    "precision", "f1", "roc_auc")
            w = csv.writer(buf)
            w.writerow(("model", *keys, "tn", "fp", "fn", "tp"))
            for name, r in reports.items():
                (tn, fp), (fn, tp) = r["confusion_matrix"]
                w.writerow((name, *(r[k] for k in keys), tn, fp, fn, tp))
            f.write(buf.getvalue().encode())
        atomic_write(out / "external_summary.csv", write_csv)
        report = {"lock": lock, "thresholds": cal["thresholds"],
                  "external_test": reports, "dataset": "ACRIMA",
                  "exact_byte_and_rgb_overlap_check": "passed",
                  "limitations": [
                      "External dataset evaluation only, not clinical validation.",
                      "Filenames and class counts audited; independent expert relabeling not performed.",
                      "Kaggle mirror matches the audited user-supplied image set; identity with the original author archive and mirror license are not independently verified.",
                      "Exact duplicates checked against the locked RIM-ONE DL manifest and within ACRIMA; near duplicates and patient overlap are unverified.",
                      "Stratified image-level bootstrap assumes independent images.",
                      "No training, model selection, threshold adjustment or probability calibration on ACRIMA."]}
        write_json(done, report)
    display(report)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    os.umask(0o077)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = Path(args.experiment) / "acrima_evaluation"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".external.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args, out)

if __name__ == "__main__":
    main()
