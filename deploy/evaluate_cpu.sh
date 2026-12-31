#!/usr/bin/env bash
# Run from the updated, trusted GitHub checkout after all training jobs finish.
set -Eeuo pipefail
if [[ $EUID -ne 0 ]]; then echo "Run as root (or use sudo)." >&2; exit 1; fi
if [[ $# -ne 1 || ( "$1" != calibrate && "$1" != test ) ]]; then
  echo "Usage: $0 calibrate|test" >&2; exit 1
fi
PHASE="$1"
SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
APP=/opt/resnet-cpu
STATE=/var/lib/resnet-cpu
OUT="$STATE/experiments/evaluation"
PY="$APP/.venv/bin/python"
ACCOUNT=resnet-train
if [[ ! -x "$PY" ]]; then echo "CPU training environment not found." >&2; exit 1; fi
if systemctl is-active --quiet resnet-cpu.service; then
  echo "Training service is still active. Wait for training to complete." >&2; exit 1
fi
"$PY" - "$STATE/experiments/status.json" <<'PY'
import json, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
if s.get("status") != "complete" or s.get("jobs_completed") != 21:
    raise SystemExit("All 21 jobs must be complete.")
PY
# Preserve the exact code used for calibration. Do not mutate training files.
for f in evaluate_ensemble.py ensemble_metrics.py; do
  if [[ -e "$OUT/calibration.json" || -e "$OUT/test_started.json" ]]; then
    if [[ ! -f "$APP/$f" ]] || ! cmp -s "$SRC/$f" "$APP/$f"; then
      echo "Calibration is locked; refusing to replace evaluation code: $f" >&2; exit 1
    fi
  else
    install -m 0644 "$SRC/$f" "$APP/$f"
  fi
done
install -d -m 0755 "$APP/tests"
install -m 0644 "$SRC/tests/test_ensemble_metrics.py" "$APP/tests/"
as_user() { runuser -u "$ACCOUNT" -- env HOME="$STATE" TORCH_HOME="$STATE/torch-cache" "$@"; }
(cd "$APP"; as_user "$PY" -m unittest discover -s tests -p test_ensemble_metrics.py -v)
threads=$(( $(nproc) / 2 ))
(( threads >= 1 )) || threads=1
if (( threads > 6 )); then threads=6; fi
as_user "$PY" "$APP/evaluate_ensemble.py" "$PHASE" --data "$STATE/prepared_dataset" --experiment "$STATE/experiments" --threads "$threads"
echo "Reports are in $OUT"
