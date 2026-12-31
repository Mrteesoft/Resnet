"""Two-phase, locked evaluation of the CPU-trained glaucoma screening ensemble."""
import argparse
import csv
import fcntl
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from ensemble_metrics import (SENSITIVITY_TARGET, BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED,
                              select_threshold, soft_vote, metrics, bootstrap_ci, roc_points)
from preprocess_dataset import MEAN, STD
from train import create_model
from workflow import MODELS, MANIFEST_SHA, sha256, write_json, atomic_write

NAMES = (*MODELS, "ensemble")
EXPECTED = {"val": {"normal": 39, "glaucoma": 23}, "test": {"normal": 118, "glaucoma": 56}}

def get_rows(data, split):
    data = Path(data)
    if split not in EXPECTED:
        raise ValueError("Only validation or test partitions can be evaluated")
    if sha256(data / "manifest.csv") != MANIFEST_SHA:
        raise ValueError("Dataset manifest checksum mismatch")
    with (data / "manifest.csv").open(newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["split"] == split),
                      key=lambda r: r["destination"])
    if Counter(r["label"] for r in rows) != EXPECTED[split]:
        raise ValueError("Incorrect split counts")
    if len({r["destination"] for r in rows}) != len(rows):
        raise ValueError("Duplicate input paths")
    for r in rows:
        p = data / r["destination"]
        if sha256(p) != r["sha256"]:
            raise ValueError(f"Input image digest mismatch: {p}")
    return rows

class EvalImages(Dataset):
    def __init__(self, data, rows):
        self.data, self.rows = Path(data), rows
        self.transform = transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ])
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.data / r["destination"]) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(r["label"] == "glaucoma")

def provenance(args):
    experiment = Path(args.experiment)
    status_path = experiment / "status.json"
    status = json.loads(status_path.read_text())
    if status.get("status") != "complete" or status.get("jobs_completed") != 21 or status.get("jobs_total") != 21:
        raise RuntimeError("All 21 training jobs must be complete")
    weights = {}
    for name in MODELS:
        p = experiment / "exports" / f"{name}.pt"
        checksum = sha256(p)
        if checksum != status["models"][name]["weights_sha256"]:
            raise ValueError(f"Export checksum mismatch: {name}")
        weights[name] = checksum
    return {
        "schema": 1, "manifest_sha256": MANIFEST_SHA, "training_status_sha256": sha256(status_path),
        "weight_sha256": weights, "model_order": list(MODELS),
        "threshold_rule": "glaucoma if score >= threshold",
        "ensemble": "equal-weight arithmetic mean of glaucoma probabilities",
        "target_sensitivity": SENSITIVITY_TARGET,
        "bootstrap_samples": BOOTSTRAP_SAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_method": "stratified image-level percentile, fixed thresholds",
        "image_size": [224, 224], "mean": list(MEAN), "std": list(STD), "class_mapping": {"normal": 0, "glaucoma": 1},
        "versions": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                     "numpy": np.__version__, "sklearn": sklearn.__version__, "pillow": Image.__version__},
        "code_sha256": {f: sha256(Path(__file__).parent / f) for f in
                        ("evaluate_ensemble.py", "ensemble_metrics.py", "train.py", "preprocess_dataset.py", "workflow.py")},
    }

def infer(args, split, protocol):
    rows = get_rows(args.data, split)  # Validation phase never opens test images.
    loader = DataLoader(EvalImages(args.data, rows), batch_size=16, shuffle=False, num_workers=0)
    labels = np.array([int(r["label"] == "glaucoma") for r in rows])
    predictions = {}
    for name in MODELS:
        print(f"Scoring {split} with {name}...", flush=True)
        model = create_model(name, pretrained=False)
        weights_path = Path(args.experiment) / "exports" / f"{name}.pt"
        if sha256(weights_path) != protocol["weight_sha256"][name]:
            raise RuntimeError("Model weights changed after protocol lock")
        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        del weights
        model.eval()
        probs, seen = [], []
        with torch.inference_mode():
            for x, y in loader:
                probs.extend(model(x).float().softmax(1)[:, 1].tolist())
                seen.extend(y.tolist())
        if not np.array_equal(seen, labels):
            raise RuntimeError("Image ordering mismatch")
        predictions[name] = np.asarray(probs, dtype=float)
        del model
    predictions["ensemble"] = soft_vote([predictions[name] for name in MODELS])
    return rows, labels, predictions

def predictions_json(rows, labels, predictions):
    # Private: use a stable manifest-relative filename for reproducibility and
    # later Grad-CAM examples, never an uploaded patient image.
    return [{"image": r["destination"], "label": int(labels[i]),
             "probabilities": {name: float(predictions[name][i]) for name in NAMES}}
            for i, r in enumerate(rows)]

def calibration(args, protocol, out):
    done = out / "calibration.json"
    if (out / "test_started.json").exists() and not done.exists():
        raise RuntimeError("Test evaluation was already started; do not recreate calibration")
    if done.exists():
        result = json.loads(done.read_text())
        if result["protocol"] != protocol:
            raise RuntimeError("Calibration is locked to a different experiment or protocol")
        print("Validation calibration already complete; reusing locked thresholds.", flush=True)
    else:
        rows, y, predictions = infer(args, "val", protocol)
        result = {"protocol": protocol, "validation": {}, "thresholds": {}}
        for name in NAMES:
            threshold = select_threshold(y, predictions[name])
            report = metrics(y, predictions[name], threshold)
            if report["sensitivity"] < SENSITIVITY_TARGET:
                raise RuntimeError("Validation sensitivity target not reached")
            result["thresholds"][name] = threshold
            result["validation"][name] = report
        write_json(out / "validation_predictions.json", predictions_json(rows, y, predictions))
        write_json(done, result)
    app = {"schema": 1, "model_order": protocol["model_order"],
           "weights_sha256": protocol["weight_sha256"],
           "weights_directory": "../exports", "image_size": protocol["image_size"],
           "mean": protocol["mean"], "std": protocol["std"], "class_mapping": protocol["class_mapping"],
           "ensemble": protocol["ensemble"], "ensemble_threshold": result["thresholds"]["ensemble"],
           "threshold_rule": protocol["threshold_rule"], "calibration_sha256": sha256(done),
           "warning": "Research screening prototype only; not a diagnosis or calibrated clinical probability."}
    write_json(out / "model_config.json", app)
    print(json.dumps({"thresholds": result["thresholds"], "validation": result["validation"]}, indent=2), flush=True)

def final_test(args, protocol, out):
    locked = out / "calibration.json"
    if not locked.is_file():
        raise RuntimeError("Run validation calibration first. Do not use the test set to choose thresholds.")
    cal = json.loads(locked.read_text())
    if cal["protocol"] != protocol:
        raise RuntimeError("Protocol changed since calibration; test evaluation refused")
    for name in NAMES:
        t = cal["thresholds"][name]
        v = cal["validation"][name]
        if t != v["threshold"] or v["sensitivity"] < SENSITIVITY_TARGET:
            raise RuntimeError("Invalid locked threshold")
    lock_content = {"protocol": protocol, "calibration_sha256": sha256(locked)}
    marker, done = out / "test_started.json", out / "test_report.json"
    if done.exists():
        old = json.loads(done.read_text())
        if old["lock"] != lock_content:
            raise RuntimeError("Existing test report belongs to a different calibration")
        print("Final test already evaluated. Returning existing result.", flush=True)
        print(json.dumps(old["test"], indent=2), flush=True)
        return
    if marker.exists() and json.loads(marker.read_text()) != lock_content:
        raise RuntimeError("Test was started with a different calibration. Refusing to score.")
    write_json(marker, lock_content)
    rows, y, predictions = infer(args, "test", protocol)
    reports = {}
    for name in NAMES:
        print(f"Computing fixed-threshold metrics and confidence intervals: {name}", flush=True)
        t = cal["thresholds"][name]
        report = metrics(y, predictions[name], t)
        report["ci95"] = bootstrap_ci(y, predictions[name], t)
        report["roc_curve"] = roc_points(y, predictions[name])
        reports[name] = report
    write_json(out / "test_predictions.json", predictions_json(rows, y, predictions))
    def csv_writer(f):
        lines = ["model,threshold,n,accuracy,sensitivity,specificity,precision,f1,roc_auc,tn,fp,fn,tp"]
        for name, v in reports.items():
            tn, fp = v["confusion_matrix"][0]
            fn, tp = v["confusion_matrix"][1]
            fields = [name, v["threshold"], v["n"], v["accuracy"], v["sensitivity"], v["specificity"],
                      v["precision"], v["f1"], v["roc_auc"], tn, fp, fn, tp]
            lines.append(",".join("" if x is None else str(x) for x in fields))
        f.write(("\n".join(lines) + "\n").encode())
    atomic_write(out / "test_summary.csv", csv_writer)
    report = {"lock": lock_content, "validation": cal["validation"], "test": reports,
              "limitations": ["Image-level evaluation, not clinical validation.",
                              "Bootstrap assumes independent images; patient-level overlap is unverified.",
                              "Intervals are stratified at fixed class prevalence and thresholds.",
                              "The validation target is not a guarantee of test sensitivity.",
                              "No external ACRIMA test or Grad-CAM assessment was performed."]}
    # Written last: an immutable completion marker for this exact test protocol.
    write_json(done, report)
    print(json.dumps({name: {k: v for k, v in r.items() if k not in ("ci95", "roc_curve")}
                      for name, r in reports.items()}, indent=2), flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["calibrate", "test"])
    p.add_argument("--data", required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.threads < 1:
        raise ValueError("Threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    os.umask(0o077)
    out = Path(args.experiment) / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".evaluation.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = provenance(args)
        if args.phase == "calibrate":
            calibration(args, protocol, out)
        else:
            final_test(args, protocol, out)

if __name__ == "__main__":
    main()
