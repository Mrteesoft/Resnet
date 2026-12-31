#!/usr/bin/env bash
# Private explainability review after both locked evaluations.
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
OUT="$EXP/gradcam_review"
exec 9>/run/lock/resnet-gradcam.lock
flock -n 9 || { echo "A Grad-CAM review is running." >&2; exit 1; }
[[ -x "$PY" && -f "$EXP/evaluation/test_report.json" && -f "$EXP/acrima_evaluation/external_report.json" && -f "$STATE/ACRIMA.zip" ]] || {
  echo "Complete both locked datasets' evaluations first." >&2; exit 1;
}
if systemctl is-active --quiet resnet-cpu.service; then
  echo "Training service is active; wait for it to finish." >&2; exit 1
fi
for f in train.py workflow.py preprocess_dataset.py ensemble_metrics.py evaluate_ensemble.py acrima_data.py evaluate_acrima.py; do
  cmp -s "$SRC/$f" "$APP/$f" || { echo "Existing locked pipeline differs: $f" >&2; exit 1; }
done
for f in gradcam.py explain_metrics.py evaluate_gradcam.py; do
  if [[ -e "$OUT/gradcam_started.json" ]] && ! cmp -s "$SRC/$f" "$APP/$f"; then
    echo "Grad-CAM run already locked; refusing to replace $f" >&2; exit 1
  fi
  install -m 0644 "$SRC/$f" "$APP/$f"
done
install -d -m 0755 "$APP/tests"
for f in test_explain_metrics.py test_gradcam.py; do
  install -m 0644 "$SRC/tests/$f" "$APP/tests/$f"
done
as_user() { runuser -u "$ACCOUNT" -- env HOME="$STATE" TORCH_HOME="$STATE/torch-cache" "$@"; }
(cd "$APP"; as_user "$PY" -m unittest discover -s tests -p test_explain_metrics.py -v; as_user "$PY" -m unittest discover -s tests -p test_gradcam.py -v)
threads=$(( $(nproc) / 2 ))
(( threads >= 1 )) || threads=1
if (( threads > 6 )); then threads=6; fi
as_user "$PY" "$APP/evaluate_gradcam.py" --data "$STATE/prepared_dataset" --archive "$STATE/ACRIMA.zip" --experiment "$EXP" --threads "$threads"
echo "Private Grad-CAM review: $OUT"
