"""Supplemental blank-map audit. Reads completed Grad-CAM run, never modifies it."""
import argparse
import csv
import fcntl
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from acrima_data import stage_acrima
from cam_diagnostic_metrics import classify_raw_cam, NORMALIZATION_FLOOR
from evaluate_ensemble import get_rows
from evaluate_gradcam import load_evaluation, read_json, TOLERANCE
from explain_metrics import RANDOM_SEEDS, compare, flat
from gradcam import image_tensor, target_layer, normalize_cam, load_trained, SIZE
from train import create_model
from workflow import MODELS, sha256, write_json, atomic_write

MODEL = "efficientnet_b0"
DENSE = "densenet121"
MAP_TOLERANCE = 5e-5

def raw_diagnostic(model, name, x, target):
    """Same class-logit, endpoint, gradient, weighting, ReLU and interpolation.

    Keep the production Grad-CAM code immutable; compare the original
    normalized result against the previously stored map before interpreting
    the raw dynamic range.
    """
    if model.training or target not in (0,1) or x.shape != (1,3,*SIZE):
        raise ValueError("Expected evaluation model and one binary-class image")
    saved = []
    def hook(_module, _inputs, output):
        saved.append(output)
        return output.clone()
    handle = target_layer(model, name).register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True))
            if logits.shape != (1,2) or len(saved)!=1 or not torch.isfinite(logits).all():
                raise RuntimeError("Unexpected model output")
            feature = saved[0]
            gradient, = torch.autograd.grad(logits[0,target],feature)
            if not torch.isfinite(feature).all() or not torch.isfinite(gradient).all():
                raise RuntimeError("Non-finite feature or gradient")
            weights = gradient.mean(dim=(2,3),keepdim=True)
            signed = (weights*feature).sum(dim=1,keepdim=True)
            raw = F.interpolate(signed.relu(),size=SIZE,mode="bilinear",align_corners=False)[0,0]
            legacy = normalize_cam(raw.detach()).cpu().numpy().astype(np.float32)
            stats, alternate = classify_raw_cam(signed.detach().cpu().numpy()[0,0],raw.detach().cpu().numpy())
            stats["feature_abs_max"] = float(feature.detach().abs().max())
            stats["gradient_abs_max"] = float(gradient.detach().abs().max())
            stats["channel_weight_abs_max"] = float(weights.detach().abs().max())
            stats["target_logit"] = float(logits.detach()[0,target])
            stats["glaucoma_score"] = float(logits.detach().float().softmax(1)[0,1])
            return legacy, stats, alternate
    finally:
        handle.remove()

def full_random(name, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+100*MODELS.index(name))
        return create_model(name,pretrained=False).eval()

def compare_saved(legacy, saved):
    if saved.shape != (224,224) or not np.isfinite(saved).all():
        raise ValueError("Invalid saved map")
    error = float(np.abs(legacy-saved).max())
    if error > MAP_TOLERANCE or flat(legacy)!=flat(saved):
        raise RuntimeError("Cannot reproduce original locked Grad-CAM map")
    return error

def source_lock(args):
    exp = Path(args.experiment)
    cal, _, _, locked = load_evaluation(args)
    prior = exp / "gradcam_review"
    report = read_json(prior/"gradcam_report.json")
    if report["lock"]!=locked or read_json(prior/"gradcam_started.json")!=locked:
        raise RuntimeError("Prior Grad-CAM review no longer matches original protocol")
    if report["summary"]["status"]!="complete" or read_json(prior/"case_manifest.json")!=report["cases"]:
        raise RuntimeError("Previous review incomplete or case manifest differs")
    if read_json(prior/"gradcam_summary.json")!=report["summary"]:
        raise RuntimeError("Previous review summary differs")
    cases = report["cases"]
    if len(cases)!=16 or len({r["case"] for r in cases})!=16:
        raise RuntimeError("Expected 16 locked review cases")
    paths = ["gradcam_report.json","gradcam_started.json","case_manifest.json","gradcam_summary.json","sanity_comparisons.csv"]
    paths += [r["maps"] for r in cases]
    hashes = {p:sha256(prior/p) for p in paths}
    lock = {
        "original_gradcam_review_lock": locked, "source_files_sha256": hashes,
        "diagnostic_code_sha256": {p:sha256(Path(__file__).parent/p)
                                   for p in ("diagnose_gradcam.py","cam_diagnostic_metrics.py")},
        "purpose":"supplemental raw-range audit; no replacement of existing scores, heatmaps or conclusions",
        "original_normalization_floor": NORMALIZATION_FLOOR,
        "map_reproduction_tolerance": MAP_TOLERANCE,
        "alternate_normalization":"exploratory only: float64 min-max if positive dynamic range, no absolute floor",
        "selection":"all 16 locked EfficientNet cases, plus originally constant trained DenseNet cases",
    }
    return cal, prior, cases, lock

def evaluate(args, out):
    cal, prior, cases, lock = source_lock(args)
    done, marker = out/"diagnostic_report.json", out/"diagnostic_started.json"
    if done.exists():
        report = read_json(done)
        if report["lock"]!=lock or read_json(marker)!=lock:
            raise RuntimeError("Existing diagnostic belongs to a different source run")
        print(json.dumps(report["summary"],indent=2),flush=True)
        return
    if marker.exists() and read_json(marker)!=lock:
        raise RuntimeError("Diagnostic protocol changed after start")
    exp = Path(args.experiment)
    rim_rows = get_rows(args.data,"test")
    with (Path(args.data)/"manifest.csv").open(newline="") as f:
        all_rim = list(csv.DictReader(f))
    with (prior/"sanity_comparisons.csv").open(newline="") as f:
        comparisons = list(csv.DictReader(f))
    keyed = {(r["case"],r["stage"],int(r["seed"]),r["model"]):r for r in comparisons}
    if len(comparisons)!=384 or len(keyed)!=384:
        raise RuntimeError("Unexpected number of original comparisons")
    with tempfile.TemporaryDirectory(prefix="acrima-",dir=out) as d:
        acrima_rows = stage_acrima(args.archive,d,all_rim)
        if acrima_rows!=read_json(exp/"acrima_evaluation"/"acrima_manifest.json"):
            raise RuntimeError("ACRIMA audit does not reproduce")
        rows = {"RIM-ONE DL test":{r["destination"]:r for r in rim_rows},
                "ACRIMA external":{r["destination"]:r for r in acrima_rows}}
        directories = {"RIM-ONE DL test":Path(args.data),"ACRIMA external":Path(d)}
        trained = {name:load_trained(name,exp/"exports"/f"{name}.pt",cal["protocol"]["weight_sha256"][name])
                   for name in (MODEL,DENSE)}
        random = {seed:full_random(MODEL,seed) for seed in RANDOM_SEEDS}
        write_json(marker, lock)
        entries = []
        for i,case in enumerate(cases,1):
            print(f"Raw map audit {i}/{len(cases)}: {case['case']}",flush=True)
            row = rows[case["dataset"]][case["image"]]
            image_path = directories[case["dataset"]]/row["destination"]
            if sha256(image_path)!=row["sha256"]:
                raise RuntimeError("Source image digest changed")
            with Image.open(image_path) as image:
                x = image_tensor(image)
            target = case["target_class"]
            with np.load(prior/case["maps"],allow_pickle=False) as maps:
                names = [MODEL]
                if case["constant_maps"][DENSE]:
                    names.append(DENSE)
                for name in names:
                    saved = maps[f"trained_{name}"]
                    original, stats, _ = raw_diagnostic(trained[name],name,x,target)
                    error = compare_saved(original,saved)
                    if abs(stats["glaucoma_score"]-case["locked_scores"][name])>TOLERANCE:
                        raise RuntimeError("Trained model score does not reproduce")
                    entries.append({"case":case["case"],"dataset":case["dataset"],
                                    "outcome":case["outcome"],"model":name,"stage":"trained",
                                    "seed":None,"target_class":target,"max_original_map_error":error,
                                    **stats,"exploratory_scale_free_comparison":None})
                trained_map = maps[f"trained_{MODEL}"]
                for seed in RANDOM_SEEDS:
                    previous = keyed[case["case"],"full",seed,MODEL]
                    original, stats, alternate = raw_diagnostic(random[seed],MODEL,x,target)
                    error = compare_saved(original,maps[f"full_{seed}_{MODEL}"])
                    if abs(stats["glaucoma_score"]-float(previous["random_glaucoma_score"]))>TOLERANCE:
                        raise RuntimeError("Randomized model score does not reproduce")
                    if flat(original)!=(previous["random_constant"]=="True"):
                        raise RuntimeError("Blank-map audit differs from original randomization result")
                    comparison = compare(trained_map,alternate) if alternate is not None else None
                    entries.append({"case":case["case"],"dataset":case["dataset"],"outcome":case["outcome"],
                                    "model":MODEL,"stage":"full","seed":seed,"target_class":target,
                                    "max_original_map_error":error,**stats,
                                    "exploratory_scale_free_comparison":comparison})
        full = [r for r in entries if r["stage"]=="full"]
        trained_eff = [r for r in entries if r["stage"]=="trained" and r["model"]==MODEL]
        dense = [r for r in entries if r["model"]==DENSE]
        def grouped(items):
            ranges = [r["resized_dynamic_range_float32"] for r in items]
            reasons = Counter(r["classification"] for r in items)
            return {"checks":len(items),"raw_map_classification":dict(reasons),
                    "raw_dynamic_range_min":min(ranges) if ranges else None,
                    "raw_dynamic_range_median":float(np.median(ranges)) if ranges else None,
                    "raw_dynamic_range_max":max(ranges) if ranges else None}
        valid = [r["exploratory_scale_free_comparison"]["spearman_rho"] for r in full
                 if r["exploratory_scale_free_comparison"] is not None
                 and r["exploratory_scale_free_comparison"]["spearman_rho"] is not None]
        summary = {
            "status":"complete",
            "original_maps_reproduced":len(entries),
            "max_original_map_error":max(r["max_original_map_error"] for r in entries),
            "efficientnet_trained":grouped(trained_eff),
            "efficientnet_fully_randomized":grouped(full),
            "densenet_original_blank_case_audit":grouped(dense),
            "exploratory_scale_free_comparison":{
                "valid_rank_correlations":len(valid),
                "median_spearman_rho":float(np.median(valid)) if valid else None,
                "high_positive_similarity_count":sum(r>=.8 for r in valid),
                "interpretation":"Tiny activations may be amplified by scale-free normalization. This cannot establish reliable explanations or replace the original test."},
            "conclusion":"The original full-randomization EfficientNet correlation remains undefined. These results characterize why the original maps were blank; no model or evaluation result was changed.",
        }
        write_json(out/"diagnostic_summary.json",summary)
        write_json(done,{"lock":lock,"summary":summary,"checks":entries,
                         "limitations":["Raw Grad-CAM dynamic range is scale dependent and not calibrated confidence.",
                                        "No clinical or anatomical validation. No automatic claim of passing the original randomization check.",
                                        "Exploratory rescaling can amplify tiny or numerical signals; no replacement maps or retraining.",
                                        "Head-only flags and original test limitations remain in the original Grad-CAM review."]})
        print(json.dumps(summary,indent=2),flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--archive",required=True)
    p.add_argument("--experiment",required=True)
    p.add_argument("--threads",type=int,default=4)
    args = p.parse_args()
    if args.threads<1:
        p.error("threads must be positive")
    os.umask(0o077)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = Path(args.experiment)/"gradcam_diagnostic"
    out.mkdir(parents=True,exist_ok=True)
    with (out/".diagnostic.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        evaluate(args,out)

if __name__ == "__main__":
    main()
