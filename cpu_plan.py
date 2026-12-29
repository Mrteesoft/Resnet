"""The extended experiment plan never uses the held-out test set."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from workflow import MANIFEST_SHA, MODELS, sha256

SEED = 42
CANDIDATES = {"lr_1e-4": {"lr": 1e-4}, "lr_3e-5": {"lr": 3e-5}}
FOLDS = 3

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def read_rows(root):
    root = Path(root)
    if sha256(root / "manifest.csv") != MANIFEST_SHA:
        raise ValueError("Not the original verified dataset split")
    with (root / "manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {("train", "normal"): 156, ("train", "glaucoma"): 93,
                ("val", "normal"): 39, ("val", "glaucoma"): 23,
                ("test", "normal"): 118, ("test", "glaucoma"): 56}
    if Counter((r["split"], r["label"]) for r in rows) != expected:
        raise ValueError("Unexpected image counts")
    if len(set(r["destination"] for r in rows)) != len(rows):
        raise ValueError("Duplicate paths")
    selected = {"train": [], "val": []}
    for r in sorted(rows, key=lambda x: x["destination"]):
        split = r["split"]
        if split == "test":
            continue  # Never read held-out test pixels for this experiment.
        p = root / r["destination"]
        if sha256(p) != r["sha256"]:
            raise ValueError(f"Image integrity check failed: {p}")
        selected[split].append({"path": r["destination"],
                                "label": int(r["label"] == "glaucoma")})
    return selected["train"], selected["val"]

def make_folds(train, folds=FOLDS):
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    labels = [r["label"] for r in train]
    return [([train[i] for i in a], [train[i] for i in b])
            for a, b in splitter.split(train, labels)]

def select_candidate(results):
    """Choose mean fold AUC at each fold's best validation-loss epoch."""
    scores = {}
    for name in CANDIDATES:
        rows = results[name]
        if len(rows) != FOLDS:
            raise ValueError("Incomplete cross-validation")
        scores[name] = {
            "mean_auc": sum(r["best_val_auc"] for r in rows) / len(rows),
            "mean_loss": sum(r["best_val_loss"] for r in rows) / len(rows),
            "fold_auc": [r["best_val_auc"] for r in rows],
        }
    winner = min(scores, key=lambda k: (-scores[k]["mean_auc"], scores[k]["mean_loss"], k))
    return winner, scores
