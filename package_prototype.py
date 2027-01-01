"""Create a minimal, private inference store from the completed experiment."""
import argparse
import os
import shutil
from pathlib import Path

from diagnose_gradcam import source_lock
from evaluate_gradcam import read_json
from workflow import MODELS, sha256, write_json

def package(args):
    exp=Path(args.experiment)
    cal, _, _, diagnostic_lock=source_lock(args)
    diagnostic=exp/"gradcam_diagnostic"
    report=read_json(diagnostic/"diagnostic_report.json")
    if report["lock"]!=diagnostic_lock or read_json(diagnostic/"diagnostic_started.json")!=diagnostic_lock:
        raise RuntimeError("Supplementary diagnostic no longer matches completed protocol")
    if report["summary"]["status"]!="complete" or read_json(diagnostic/"diagnostic_summary.json")!=report["summary"]:
        raise RuntimeError("Grad-CAM diagnostic is incomplete")
    original=read_json(exp/"evaluation"/"model_config.json")
    protocol=cal["protocol"]
    expected={
        "schema":1,"model_order":protocol["model_order"],"weights_sha256":protocol["weight_sha256"],
        "weights_directory":"../exports","image_size":protocol["image_size"],"mean":protocol["mean"],
        "std":protocol["std"],"class_mapping":protocol["class_mapping"],"ensemble":protocol["ensemble"],
        "ensemble_threshold":cal["thresholds"]["ensemble"],"threshold_rule":protocol["threshold_rule"],
        "calibration_sha256":sha256(exp/"evaluation"/"calibration.json"),
        "warning":"Research screening prototype only; not a diagnosis or calibrated clinical probability.",
    }
    if original!=expected:
        raise RuntimeError("Original inference configuration differs from locked calibration")
    cfg={**original,"weights_directory":".","versions":protocol["versions"],
         "source_digests":{
             "model_config_sha256":sha256(exp/"evaluation"/"model_config.json"),
             "test_report_sha256":sha256(exp/"evaluation"/"test_report.json"),
             "external_report_sha256":sha256(exp/"acrima_evaluation"/"external_report.json"),
             "gradcam_report_sha256":sha256(exp/"gradcam_review"/"gradcam_report.json"),
             "gradcam_diagnostic_sha256":sha256(diagnostic/"diagnostic_report.json"),
         }}
    store=Path(args.store)
    store.mkdir(parents=True,exist_ok=True)
    for name in MODELS:
        src=exp/"exports"/f"{name}.pt"
        dst=store/f"{name}.pt"
        if sha256(src)!=cfg["weights_sha256"][name]:
            raise RuntimeError(f"Source weights do not match: {name}")
        shutil.copyfile(src,dst)
        if sha256(dst)!=cfg["weights_sha256"][name]:
            raise RuntimeError(f"Copied weight digest differs: {name}")
    write_json(store/"prototype_config.json",cfg)
    print("Verified and packaged the three frozen models and calibration; no retinal images copied.",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--experiment",required=True)
    p.add_argument("--data",required=True)
    p.add_argument("--archive",required=True)
    p.add_argument("--store",required=True)
    args=p.parse_args()
    os.umask(0o027)
    package(args)

if __name__=="__main__":
    main()
