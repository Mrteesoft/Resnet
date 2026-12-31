"""Validation-only threshold selection and fixed-threshold metrics."""
import math
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

SENSITIVITY_TARGET = 0.90
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 42

def checked_inputs(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected one matching vector of binary labels with both classes present")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected finite probabilities between zero and one")
    return y.astype(int), p

def soft_vote(probabilities):
    a = np.asarray(probabilities, dtype=float)
    if a.ndim != 2 or a.shape[0] != 3 or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Expected three probability vectors in model order")
    return a.mean(axis=0)

def select_threshold(y, p, target=SENSITIVITY_TARGET):
    """Maximize specificity subject to empirical validation sensitivity >= target.

    Highest feasible probability threshold achieves this with the rule p >= t.
    Ties at the cutoff are included, rather than split artificially.
    """
    y, p = checked_inputs(y, p)
    if not 0 < target <= 1:
        raise ValueError("Sensitivity target must be in (0, 1]")
    positives = np.sort(p[y == 1])[::-1]
    required = math.ceil(target * len(positives))
    return float(positives[required - 1])

def metrics(y, p, threshold):
    y, p = checked_inputs(y, p)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    pred = p >= threshold
    tp = int(np.sum((y == 1) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "n": len(y), "threshold": float(threshold),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": (tp + tn) / len(y),
        "sensitivity": sensitivity, "specificity": specificity,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(y, p)),
    }

METRIC_KEYS = ("accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc")

def bootstrap_ci(y, p, threshold, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
    """Percentile bootstrap with fixed class counts; never reselect threshold."""
    y, p = checked_inputs(y, p)
    if samples < 1:
        raise ValueError("At least one bootstrap sample required")
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = {key: [] for key in METRIC_KEYS}
    for _ in range(samples):
        i = np.concatenate([rng.choice(pos, len(pos), replace=True),
                            rng.choice(neg, len(neg), replace=True)])
        result = metrics(y[i], p[i], threshold)
        for key in METRIC_KEYS:
            if result[key] is not None:
                values[key].append(result[key])
    return {key: {"lower": float(np.percentile(v, 2.5)) if v else None,
                  "upper": float(np.percentile(v, 97.5)) if v else None,
                  "valid_replicates": len(v)} for key, v in values.items()}

def roc_points(y, p):
    y, p = checked_inputs(y, p)
    fpr, tpr, thresholds = roc_curve(y, p)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
            "thresholds": [float(v) if math.isfinite(v) else None for v in thresholds]}
