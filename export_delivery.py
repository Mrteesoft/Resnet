"""Build a private, allowlisted delivery ZIP on the already-tested VPS."""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
APP = Path("/opt/resnet-prototype")
TRAIN = Path("/opt/resnet-cpu")
STATE = Path("/var/lib/resnet-cpu")
EXP = STATE / "experiments"
ML = TRAIN / ".venv/bin/python"
UI = APP / ".ui-venv/bin/python"
STORE = APP / "model_store"
NAMES = ("resnet50", "densenet121", "efficientnet_b0", "ensemble")
RUNTIME_FILES = (
    "prototype_app.py", "prototype_core.py", "prototype_client.py",
    "prototype_worker.py", "prototype_engine.py", "prototype_smoke.py",
    "train.py", "workflow.py", "preprocess_dataset.py", "gradcam.py",
    "explain_metrics.py", ".streamlit/config.toml", "tests/test_prototype_core.py",
    "tests/test_prototype_client.py",
)
PIPELINE_FILES = (
    "cpu_experiment.py", "cpu_plan.py", "train.py", "workflow.py",
    "preprocess_dataset.py", "prepare_dataset.py", "setup_data.py",
    "ensemble_metrics.py", "evaluate_ensemble.py", "acrima_data.py",
    "evaluate_acrima.py", "gradcam.py", "explain_metrics.py",
    "evaluate_gradcam.py", "cam_diagnostic_metrics.py", "diagnose_gradcam.py",
    "requirements.txt", "deploy/CPU_TRAINING.md", "deploy/EVALUATION.md",
    "deploy/ACRIMA.md", "deploy/GRADCAM.md", "deploy/GRADCAM_DIAGNOSTIC.md",
)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def command(*args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)

def freeze(python):
    raw = command(python, "-m", "pip", "freeze", capture_output=True, text=True).stdout
    pins = []
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", line):
            raise RuntimeError("Nonportable or unpinned dependency; review before distributing.")
        pins.append(line)
    return pins

def select_metrics(source, key):
    fields = ("n", "threshold", "confusion_matrix", "accuracy", "sensitivity",
              "specificity", "precision", "f1", "roc_auc", "ci95")
    return {name: {k: source[key][name][k] for k in fields if k in source[key][name]}
            for name in NAMES}

def verify_real_cases(config):
    """Two fixed existing test images; compare to locked stored scores only."""
    command("systemctl", "is-active", "--quiet", "resnet-prototype.service")
    health = command("curl", "-fsS", "http://127.0.0.1:8501/_stcore/health", capture_output=True).stdout
    if health.strip() != b"ok":
        raise RuntimeError("Prototype health check failed")
    rows = read(EXP / "evaluation/test_predictions.json")
    base = STATE / "prepared_dataset"
    with (base / "manifest.csv").open(newline="") as f:
        manifest = {r["destination"]:r for r in csv.DictReader(f) if r["split"] == "test"}
    # A verification of implementation parity, not a new clinical evaluation.
    errors = []
    for label in (0, 1):
        case = sorted((r for r in rows if r["label"] == label), key=lambda r:r["image"])[0]
        record = manifest[case["image"]]
        path = base / record["destination"]
        if sha(path) != record["sha256"]:
            raise RuntimeError("Original test image checksum differs")
        if path.stat().st_size > 10*1024*1024:
            raise RuntimeError("Selected research image exceeds prototype input limit")
        raw = command("runuser", "-u", "resnet-demo", "--", "env", "HOME=/var/lib/resnet-prototype",
                      "PYTHONDONTWRITEBYTECODE=1", ML, "-E", "-s", "-B", APP/"prototype_worker.py",
                      "--store", STORE, "--threads", "2", input=path.read_bytes(),
                      capture_output=True, timeout=180).stdout
        result = json.loads(raw)
        actual = {**result["scores"], "ensemble": result["ensemble_score"]}
        error = max(abs(actual[name]-case["probabilities"][name]) for name in NAMES)
        if error > 5e-5 or result["threshold"] != config["ensemble_threshold"]:
            raise RuntimeError("Prototype score disagrees with frozen evaluation")
        if result["target"] != int(case["probabilities"]["ensemble"] >= config["ensemble_threshold"]):
            raise RuntimeError("Prototype decision disagrees with frozen evaluation")
        if set(result["constant_maps"]) != set(NAMES):
            raise RuntimeError("Explanation output incomplete")
        errors.append(error)
        print(f"Existing research case {label+1}/2: frozen score and decision reproduced.", flush=True)
    return {"status": "passed", "cases_checked": 2, "maximum_score_difference": max(errors),
            "tolerance": 5e-5,
            "note": "Implementation parity only, not clinical validation. No case images or identities included."}

def build(output):
    cfg = read(STORE/"prototype_config.json")
    for name in NAMES[:-1]:
        if sha(STORE/f"{name}.pt") != cfg["weights_sha256"][name]:
            raise RuntimeError("Frozen weight checksum differs")
    for f in RUNTIME_FILES:
        if sha(APP/f) != sha(SRC/f):
            raise RuntimeError(f"Installed application differs from current source: {f}")
    pairings = {
        "model_config_sha256":"evaluation/model_config.json",
        "test_report_sha256":"evaluation/test_report.json",
        "external_report_sha256":"acrima_evaluation/external_report.json",
        "gradcam_report_sha256":"gradcam_review/gradcam_report.json",
        "gradcam_diagnostic_sha256":"gradcam_diagnostic/diagnostic_report.json",
    }
    for key, path in pairings.items():
        if sha(EXP/path) != cfg["source_digests"][key]:
            raise RuntimeError(f"Locked research report differs: {path}")
    checks = verify_real_cases(cfg)
    ml = freeze(ML)
    ui = freeze(UI)
    torch = [p for p in ml if p.split("==")[0].lower() in ("torch","torchvision")]
    if len(torch)!=2 or any("+cu" in p.lower() for p in torch):
        raise RuntimeError("Expected two pinned CPU PyTorch wheels")
    ml = [p for p in ml if p not in torch]
    # No paths, URLs, private environment variables, or dataset/filename lists.
    metrics = {
        "training": read(EXP/"status.json"),
        "validation": select_metrics(read(EXP/"evaluation/calibration.json"),"validation"),
        "rim_one_dl_test": select_metrics(read(EXP/"evaluation/test_report.json"),"test"),
        "acrima_external_test": select_metrics(read(EXP/"acrima_evaluation/external_report.json"),"external_test"),
        "gradcam_summary": read(EXP/"gradcam_review/gradcam_summary.json"),
        "gradcam_diagnostic_summary": read(EXP/"gradcam_diagnostic/diagnostic_summary.json"),
        "software_parity_test": checks,
        "warning":"Research demonstration only; neither test set meets the 90% ensemble sensitivity target. No clinical validation.",
    }
    prefix = "glaucoma-research-prototype/"
    entries = {}
    for f in RUNTIME_FILES:
        entries[f] = APP/f
    for name in NAMES[:-1]:
        entries[f"model_store/{name}.pt"] = STORE/f"{name}.pt"
    entries["model_store/prototype_config.json"] = STORE/"prototype_config.json"
    for f in PIPELINE_FILES:
        entries[f"research_pipeline/{f}"] = SRC/f
    entries["delivery_setup.py"] = SRC/"delivery_setup.py"
    entries["delivery_run.py"] = SRC/"delivery_run.py"
    entries["README.md"] = SRC/"deploy/DELIVERY_README.md"
    generated = {
        "requirements-torch.txt": ("\n".join(torch)+"\n").encode(),
        "requirements-ml.txt": ("\n".join(ml)+"\n").encode(),
        "requirements-ui.txt": ("\n".join(ui)+"\n").encode(),
        "reports/research_summary.json": (json.dumps(metrics, indent=2, allow_nan=False)+"\n").encode(),
    }
    checksum = [f"{sha(path)}  {name}" for name,path in sorted(entries.items())]
    checksum += [f"{hashlib.sha256(data).hexdigest()}  {name}" for name,data in sorted(generated.items())]
    generated["SHA256SUMS"] = ("\n".join(checksum)+"\n").encode()
    fd, tmp = tempfile.mkstemp(prefix=".glaucoma-delivery-",suffix=".zip",dir=output.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for name, path in entries.items():
                z.write(path, prefix+name)
            for name, data in generated.items():
                z.writestr(prefix+name, data)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None or set(z.namelist()) != {prefix+n for n in (*entries,*generated)}:
                raise RuntimeError("ZIP content verification failed")
            for name, row in (line.split("  ", 1)[::-1] for line in checksum):
                with z.open(prefix+name) as f:
                    if hashlib.file_digest(f,"sha256").hexdigest() != row:
                        raise RuntimeError("ZIP member digest mismatch")
        os.chmod(tmp, 0o600)
        # Never replace a previously delivered archive without an explicit
        # user decision; choose another output name if one exists.
        os.link(tmp, output)
    finally:
        Path(tmp).unlink(missing_ok=True)
    print(f"Delivery ZIP verified: {output} ({output.stat().st_size/1024**2:.1f} MiB)")
    print(f"SHA-256: {sha(output)}")

if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/root/glaucoma-research-prototype.zip")
    args = parser.parse_args()
    output = Path(args.output).absolute()
    if os.geteuid() != 0:
        raise SystemExit("Run as root on the completed VPS.")
    if output.exists():
        raise SystemExit("Delivery ZIP already exists; choose a new --output path.")
    build(output)
