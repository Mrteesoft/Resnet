"""Deterministic case selection, map fusion and randomization diagnostics."""
from collections import Counter
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

CATEGORIES = ("TP", "TN", "FP", "FN")
NAMES = ("resnet50", "densenet121", "efficientnet_b0", "ensemble")
MAP_SIZE = (224, 224)
CASE_SEED = 42
CASES_PER_CATEGORY = 2
RANDOM_SEEDS = (31415, 31416, 31417)

def category(label, score, threshold):
    pred = int(score >= threshold)
    return {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[label, pred]

def select_cases(predictions, threshold, dataset_index):
    """Fixed-seed sampling without replacement within outcome strata."""
    if len({p["image"] for p in predictions}) != len(predictions):
        raise ValueError("Prediction list contains duplicate paths")
    rng = np.random.default_rng(CASE_SEED + dataset_index)
    groups = {c: [] for c in CATEGORIES}
    for p in sorted(predictions, key=lambda r: r["image"]):
        c = category(p["label"], p["probabilities"]["ensemble"], threshold)
        groups[c].append(p)
    selected = []
    for c in CATEGORIES:
        candidates = groups[c]
        n = min(CASES_PER_CATEGORY, len(candidates))
        for i in sorted(rng.choice(len(candidates), n, replace=False).tolist()):
            selected.append((c, candidates[i]))
    return selected, dict(Counter({k: len(v) for k, v in groups.items()}))

def checked_map(a):
    a = np.asarray(a, dtype=np.float32)
    if a.shape != MAP_SIZE or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Expected a finite 224x224 Grad-CAM map in [0,1]")
    return a

def fuse(maps):
    """Equal average of three normalized maps; do not renormalize the fusion."""
    if len(maps) != 3:
        raise ValueError("Exactly three maps required")
    return np.mean([checked_map(a) for a in maps], axis=0, dtype=np.float32)

def flat(a):
    return bool(np.ptp(checked_map(a)) <= 1e-8)

def compare(a, b):
    a, b = checked_map(a), checked_map(b)
    a_flat, b_flat = flat(a), flat(b)
    rho = None if a_flat or b_flat else float(spearmanr(a.ravel(), b.ravel()).statistic)
    if rho is not None and not np.isfinite(rho):
        rho = None
    return {"spearman_rho": rho, "mean_absolute_difference": float(np.abs(a-b).mean()),
            "trained_constant": a_flat, "random_constant": b_flat,
            "high_positive_similarity": rho is not None and rho >= 0.8}

def summarize(entries):
    valid = [r["spearman_rho"] for r in entries if r["spearman_rho"] is not None]
    return {
        "comparisons": len(entries), "valid_rank_correlations": len(valid),
        "median_spearman_rho": float(np.median(valid)) if valid else None,
        "median_absolute_difference": float(np.median([r["mean_absolute_difference"] for r in entries])) if entries else None,
        "high_positive_similarity_count": sum(r["high_positive_similarity"] for r in entries),
        "trained_constant_count": sum(r["trained_constant"] for r in entries),
        "random_constant_count": sum(r["random_constant"] for r in entries),
        # 0.8 is a project review flag, not a published or clinical pass cutoff.
        "review_flag": ("inspect" if len(valid) != len(entries) or any(r["high_positive_similarity"] for r in entries)
                        else "no_high_similarity_flag"),
    }

def overlay(image, cam):
    """Red/orange/yellow heat for high values, transparent for zero activation."""
    a = checked_map(cam)
    im = np.asarray(image.convert("RGB").resize(MAP_SIZE[::-1], Image.Resampling.BILINEAR),
                    dtype=np.float32) / 255.0
    # A fixed continuous color scale. Alpha follows activation magnitude.
    heat = np.stack([np.minimum(a * 2, 1), np.clip(2*a - 0.55, 0, 1),
                     np.zeros_like(a)], axis=-1)
    alpha = (0.58 * a)[..., None]
    return Image.fromarray(np.round(np.clip(im * (1-alpha) + heat * alpha, 0, 1)*255).astype(np.uint8))
