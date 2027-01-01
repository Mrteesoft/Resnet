#!/usr/bin/env bash
# Supplemental diagnostic, no changes to the original experiment or Grad-CAM review.
set -Eeuo pipefail
umask 077
[[ $EUID -eq 0 ]] || { echo "Run as root (or use sudo)." >&2; exit 1; }
[[ $# -eq 0 ]] || { echo "Usage: $0" >&2; exit 1; }
SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
APP=/opt/resnet-cpu
STATE=/var/lib/resnet-cpu
ACCOUNT=resnet-train
PY="$APP/.venv/bin/python"
EXP="$STATE/experiments"
OUT="$EXP/gradcam_diagnostic"
exec 9>/run/lock/resnet-gradcam-diagnostic.lock
flock -n 9 || { echo "A diagnostic already runs." >&2; exit 1; }
[[ -x "$PY" && -f "$EXP/gradcam_review/gradcam_report.json" && -f "$STATE/ACRIMA.zip" ]] || {
  echo "Complete the original Grad-CAM review first." >&2; exit 1;
}
if systemctl is-active --quiet resnet-cpu.service; then
  echo "Training is still active." >&2; exit 1
fi
for f in train.py workflow.py preprocess_dataset.py ensemble_metrics.py evaluate_ensemble.py acrima_data.py evaluate_acrima.py gradcam.py explain_metrics.py evaluate_gradcam.py; do
  cmp -s "$SRC/$f" "$APP/$f" || { echo "Locked source code differs: $f" >&2; exit 1; }
done
for f in cam_diagnostic_metrics.py diagnose_gradcam.py; do
  if [[ -e "$OUT/diagnostic_started.json" ]] && ! cmp -s "$SRC/$f" "$APP/$f"; then
    echo "Diagnostic was locked to different code: $f" >&2; exit 1
  fi
  install -m 0644 "$SRC/$f" "$APP/$f"
done
install -d -m 0755 "$APP/tests"
for f in test_cam_diagnostic_metrics.py test_diagnose_gradcam.py; do
  install -m 0644 "$SRC/tests/$f" "$APP/tests/$f"
done
as_user() { runuser -u "$ACCOUNT" -- env HOME="$STATE" TORCH_HOME="$STATE/torch-cache" "$@"; }
(cd "$APP"; as_user "$PY" -m unittest discover -s tests -p test_cam_diagnostic_metrics.py -v; as_user "$PY" -m unittest discover -s tests -p test_diagnose_gradcam.py -v)
threads=$(( $(nproc) / 2 ))
(( threads >= 1 )) || threads=1
if (( threads > 6 )); then threads=6; fi
as_user "$PY" "$APP/diagnose_gradcam.py" --data "$STATE/prepared_dataset" --archive "$STATE/ACRIMA.zip" --experiment "$EXP" --threads "$threads"
echo "Diagnostic reports: $OUT"
