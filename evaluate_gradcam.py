"""Private Grad-CAM case review and model-parameter randomization checks."""
import argparse
import copy
import fcntl
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from acrima_data import stage_acrima
from ensemble_metrics import metrics
from evaluate_acrima import original_lock
from evaluate_ensemble import get_rows
from explain_metrics import (NAMES, CASE_SEED, CASES_PER_CATEGORY, RANDOM_SEEDS,
                             select_cases, fuse, compare, summarize, overlay, flat)
from gradcam import LAYER_NAMES, gradcam, image_tensor, load_trained
from train import create_model
from workflow import MODELS, sha256, write_json, atomic_write

LABELS = ("Normal", "Glaucoma")
TOLERANCE = 5e-5
SHORT_NAMES = ("ResNet50", "DenseNet121", "EfficientNet-B0", "Ensemble")

def read_json(path):
    return json.loads(Path(path).read_text())

def load_evaluation(args):
    exp = Path(args.experiment)
    cal, external_lock = original_lock(args)
    internal = exp / "evaluation"
    external = exp / "acrima_evaluation"
    test = read_json(internal / "test_report.json")
    ext = read_json(external / "external_report.json")
    if ext["lock"] != external_lock or read_json(external / "external_started.json") != external_lock:
        raise RuntimeError("ACRIMA external evaluation lock differs")
    if ext["thresholds"] != cal["thresholds"]:
        raise RuntimeError("ACRIMA thresholds differ from original calibration")
    files = (internal / "test_report.json", internal / "test_predictions.json",
             external / "external_report.json", external / "external_predictions.json",
             external / "acrima_manifest.json")
    lock = {
        "source_lock": external_lock,
        "evaluation_file_sha256": {str(p.relative_to(exp)): sha256(p) for p in files},
        "code_sha256": {f: sha256(Path(__file__).parent / f)
                        for f in ("gradcam.py", "explain_metrics.py", "evaluate_gradcam.py")},
        "target": "same class as frozen ensemble threshold decision for all three networks",
        "class_score": "pre-softmax class logit",
        "layers": LAYER_NAMES,
        "fusion": "equal mean of three individually normalized maps, no rescaling after fusion",
        "case_seed": CASE_SEED, "cases_per_outcome_per_dataset": CASES_PER_CATEGORY,
        "randomization_seeds": list(RANDOM_SEEDS),
        "randomization": ["classifier-head-only", "fully independently initialized (no pretrained weights)"],
        "review_rule": "flag any constant map or Spearman rho >=0.8; review is descriptive, not clinical validation",
        "score_tolerance": TOLERANCE,
    }
    return cal, test, ext, lock

def validate_predictions(rows, predictions, report, thresholds):
    if len(rows) != len(predictions):
        raise RuntimeError("Image and saved prediction counts differ")
    labels = {r["destination"]: int(r["label"] == "glaucoma") for r in rows}
    seen = set()
    y, scores = [], {name: [] for name in NAMES}
    for r in predictions:
        name = r["image"]
        if name in seen or name not in labels or r["label"] != labels[name]:
            raise RuntimeError("Saved prediction label/path does not match audited data")
        seen.add(name)
        probs = r["probabilities"]
        if set(probs) != set(NAMES) or any(not 0 <= probs[k] <= 1 for k in NAMES):
            raise RuntimeError("Invalid saved probability")
        if not np.isclose(probs["ensemble"], np.mean([probs[k] for k in MODELS]), rtol=0, atol=1e-10):
            raise RuntimeError("Saved ensemble score is not equal soft-voting")
        y.append(r["label"])
        for name in NAMES:
            scores[name].append(probs[name])
    for name in NAMES:
        result = metrics(y, scores[name], thresholds[name])
        old = report[name]
        if result["confusion_matrix"] != old["confusion_matrix"] or result["n"] != old["n"]:
            raise RuntimeError("Predictions no longer match evaluation confusion matrix")
        if not np.isclose(result["roc_auc"], old["roc_auc"], atol=1e-10, rtol=0):
            raise RuntimeError("Predictions no longer match evaluation AUC")

def head(model, name):
    if name == "resnet50":
        return model.fc
    if name == "densenet121":
        return model.classifier
    return model.classifier[1]

def build_models(args, protocol):
    exp = Path(args.experiment)
    trained, random = {}, {}
    for i, name in enumerate(MODELS):
        trained[name] = load_trained(name, exp / "exports" / f"{name}.pt", protocol["weight_sha256"][name])
        for seed in RANDOM_SEEDS:
            # Separate copied model: never randomize the actual evaluated weights.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 100*i)
                classifier_random = copy.deepcopy(trained[name])
                head(classifier_random, name).reset_parameters()
                classifier_random.eval()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 100*i)
                fully_random = create_model(name, pretrained=False).eval()
            random["head", seed, name] = classifier_random
            random["full", seed, name] = fully_random
    return trained, random

def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()

def save_figure(path, im, header, columns, rows):
    # Each tile is (title, subtitle, optional map); None shows the original.
    w, tile, gap, top = 252, 224, 12, 88
    canvas = Image.new("RGB", (gap + columns*w, top + len(rows)*302), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    title_font, sub_font = font(20), font(14)
    draw.text((12, 10), header[0], fill="#152337", font=title_font)
    draw.text((12, 43), header[1], fill="#334155", font=sub_font)
    for r, row in enumerate(rows):
        for c, (title, subtitle, cam) in enumerate(row):
            x, y = gap+c*w, top+r*302
            tile_image = im.resize((tile,tile), Image.Resampling.BILINEAR) if cam is None else overlay(im, cam)
            draw.text((x, y), title, fill="#152337", font=sub_font)
            canvas.paste(tile_image, (x, y+28))
            draw.text((x, y+260), subtitle, fill="#334155", font=sub_font)
    atomic_write(path, lambda f: canvas.save(f, format="PNG"))

def case_review(case_id, dataset, category, record, directory, row, trained, random, threshold, out):
    image_path = Path(directory) / row["destination"]
    if sha256(image_path) != row["sha256"]:
        raise RuntimeError("Selected image digest differs")
    with Image.open(image_path) as image:
        im = image.convert("RGB")
    x = image_tensor(im)
    target = int(record["probabilities"]["ensemble"] >= threshold)
    maps, probs = {}, {}
    for name in MODELS:
        maps[name], probs[name] = gradcam(trained[name], name, x, target)
        if abs(probs[name]-record["probabilities"][name]) > TOLERANCE:
            raise RuntimeError(f"Grad-CAM score differs from saved test score: {name}")
    maps["ensemble"] = fuse([maps[name] for name in MODELS])
    probs["ensemble"] = float(np.mean([probs[name] for name in MODELS]))
    if abs(probs["ensemble"] - record["probabilities"]["ensemble"]) > TOLERANCE or int(probs["ensemble"] >= threshold) != target:
        raise RuntimeError("Grad-CAM decision differs from saved test decision")
    arrays = {f"trained_{k}": v for k,v in maps.items()}
    comparisons, panels = [], {}
    for stage in ("head", "full"):
        for seed in RANDOM_SEEDS:
            r_maps = {}
            r_probs = {}
            for name in MODELS:
                r_maps[name], r_probs[name] = gradcam(random[stage,seed,name], name, x, target)
            r_maps["ensemble"] = fuse([r_maps[name] for name in MODELS])
            r_probs["ensemble"] = float(np.mean([r_probs[name] for name in MODELS]))
            for name in NAMES:
                arrays[f"{stage}_{seed}_{name}"] = r_maps[name]
                comparisons.append({"case": case_id, "dataset": dataset, "outcome": category,
                                    "stage": stage, "seed": seed, "model": name,
                                    "random_glaucoma_score": r_probs[name],
                                    **compare(maps[name], r_maps[name])})
            if seed == RANDOM_SEEDS[0]:
                panels[stage] = r_maps
    header = [f"{dataset}  |  {case_id}  |  {category}",
              f"Reference: {LABELS[record['label']]}  |  Ensemble decision: {LABELS[target]}  |  Grad-CAM target: {LABELS[target]}"]
    def subtitle(name):
        return f"G score {probs[name]:.3f}" + ("  |  constant map" if flat(maps[name]) else "")
    tiles = [("Input", "Resized to 224 x 224", None)]
    tiles += [(title, subtitle(name), maps[name]) for title,name in zip(SHORT_NAMES, NAMES)]
    save_figure(out/"cases"/f"{case_id}_gradcam.png", im, header, 5, [tiles])
    sanity_rows = []
    for title,name in zip(SHORT_NAMES, NAMES):
        sanity_rows.append([(f"{title}: trained", "Constant" if flat(maps[name]) else "Frozen weights", maps[name]),
                            ("Head randomized", f"Seed {RANDOM_SEEDS[0]}", panels["head"][name]),
                            ("All weights randomized", f"Seed {RANDOM_SEEDS[0]}", panels["full"][name])])
    save_figure(out/"cases"/f"{case_id}_randomization.png", im, header, 3, sanity_rows)
    atomic_write(out/"cases"/f"{case_id}_maps.npz", lambda f: np.savez_compressed(f, **arrays))
    return {"case": case_id, "dataset": dataset, "image": row["destination"],
            "outcome": category, "true_label": record["label"], "target_class": target,
            "locked_scores": record["probabilities"], "recomputed_scores": probs,
            "constant_maps": {k: flat(v) for k,v in maps.items()},
            "figure": f"cases/{case_id}_gradcam.png",
            "randomization_figure": f"cases/{case_id}_randomization.png",
            "maps": f"cases/{case_id}_maps.npz"}, comparisons

def evaluate(args, out):
    cal, test, ext, lock = load_evaluation(args)
    complete = out / "gradcam_report.json"
    started = out / "gradcam_started.json"
    if complete.exists():
        result = read_json(complete)
        if result["lock"] != lock or read_json(started) != lock:
            raise RuntimeError("Completed explanation review uses another protocol")
        print(json.dumps(result["summary"], indent=2), flush=True)
        return
    if started.exists() and read_json(started) != lock:
        raise RuntimeError("An existing explanation run uses another protocol")
    exp = Path(args.experiment)
    # Primary test rows verify all 174 exact file digests.
    rim_rows = get_rows(args.data, "test")
    rim_preds = read_json(exp / "evaluation" / "test_predictions.json")
    ext_preds = read_json(exp / "acrima_evaluation" / "external_predictions.json")
    import csv
    with (Path(args.data) / "manifest.csv").open(newline="") as f:
        all_rim = list(csv.DictReader(f))
    with tempfile.TemporaryDirectory(prefix="acrima-", dir=out) as temporary:
        external_rows = stage_acrima(args.archive, temporary, all_rim)
        if external_rows != read_json(exp / "acrima_evaluation" / "acrima_manifest.json"):
            raise RuntimeError("Current ACRIMA audit differs from completed external evaluation")
        datasets = [
            ("RIM-ONE DL test", "rim", args.data, rim_rows, rim_preds, test["test"]),
            ("ACRIMA external", "acrima", temporary, external_rows, ext_preds, ext["external_test"]),
        ]
        threshold = cal["thresholds"]["ensemble"]
        selections, counts = [], {}
        for i,(dataset, short, directory, rows, predictions, report) in enumerate(datasets):
            validate_predictions(rows, predictions, report, cal["thresholds"])
            chosen, population = select_cases(predictions, threshold, i)
            counts[short] = {"available": population, "selected": {c: sum(c==x[0] for x in chosen) for c in population}}
            by_name = {r["destination"]: r for r in rows}
            for j,(category, record) in enumerate(chosen):
                selections.append((f"{short}-{j+1:02d}-{category.lower()}", dataset, category,
                                   record, directory, by_name[record["image"]]))
        print(f"Selected {len(selections)} cases: {counts}", flush=True)
        write_json(started, lock)
        trained, random = build_models(args, cal["protocol"])
        records, comparisons = [], []
        for n, selection in enumerate(selections, 1):
            print(f"Grad-CAM case {n}/{len(selections)}: {selection[0]}", flush=True)
            record, checks = case_review(*selection, trained, random, threshold, out)
            records.append(record)
            comparisons.extend(checks)
        summary = {
            "status": "complete",
            "cases_explained": len(records),
            "selection": counts,
            "comparison_counts": len(comparisons),
            "diagnostics": {
                stage: {name: summarize([r for r in comparisons if r["stage"] == stage and r["model"] == name])
                        for name in NAMES} for stage in ("head", "full")},
            "review": "Visual inspection required before prototype deployment; randomization diagnostics are not clinical validation.",
        }
        write_json(out/"gradcam_summary.json", summary)
        write_json(out/"case_manifest.json", records)
        def csv_writer(f):
            import io
            buf = io.StringIO(newline="")
            w = csv.DictWriter(buf, fieldnames=list(comparisons[0]))
            w.writeheader()
            w.writerows(comparisons)
            f.write(buf.getvalue().encode())
        atomic_write(out/"sanity_comparisons.csv", csv_writer)
        write_json(complete, {"lock": lock, "summary": summary, "cases": records,
                             "limitations": [
                                 "Target class is the ensemble decision, common to all maps, not each network's own independent decision.",
                                 "Grad-CAM is a coarse visualization of class-logit sensitivity, not proof of causation or anatomical localization.",
                                 "Averaged maps are a project fusion heuristic, not an attribution mathematically derived from averaged probabilities.",
                                 "A fixed, outcome-stratified sample is descriptive, not representative of all images.",
                                 "Head-only and fully randomized checks are a limited parameter-randomization diagnostic, not a label-randomization study.",
                                 "The 0.8 positive Spearman flag is a project review heuristic, not an established clinical or literature cutoff.",
                                 "No expert anatomical annotations or clinical validation were performed."]})
        print(json.dumps(summary, indent=2), flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--archive", required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    os.umask(0o077)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = Path(args.experiment) / "gradcam_review"
    out.mkdir(exist_ok=True, parents=True)
    (out / "cases").mkdir(exist_ok=True)
    with (out/".gradcam.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args, out)

if __name__ == "__main__":
    main()
