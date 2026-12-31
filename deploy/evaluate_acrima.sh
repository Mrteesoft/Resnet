#!/usr/bin/env bash
# Evaluate the original authorized ACRIMA archive; never train on it.
set -Eeuo pipefail
umask 077
[[ $EUID -eq 0 ]] || { echo "Run as root (or use sudo)." >&2; exit 1; }
[[ $# -le 1 ]] || { echo "Usage: $0 [path/to/ACRIMA.zip]" >&2; exit 1; }
SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
APP=/opt/resnet-cpu
STATE=/var/lib/resnet-cpu
ACCOUNT=resnet-train
PY="$APP/.venv/bin/python"
ARCHIVE="$STATE/ACRIMA.zip"
OUT="$STATE/experiments/acrima_evaluation"
exec 9>/run/lock/resnet-acrima.lock
flock -n 9 || { echo "ACRIMA evaluation is already running." >&2; exit 1; }
[[ -x "$PY" && -f "$STATE/experiments/evaluation/test_report.json" ]] || {
  echo "Complete the original RIM-ONE DL evaluation first." >&2; exit 1;
}
if systemctl is-active --quiet resnet-cpu.service; then
  echo "Training is active; wait until it finishes." >&2; exit 1
fi
for f in evaluate_ensemble.py ensemble_metrics.py train.py preprocess_dataset.py workflow.py; do
  cmp -s "$SRC/$f" "$APP/$f" || { echo "Locked evaluation code differs: $f" >&2; exit 1; }
done
if [[ $# -eq 1 ]]; then
  [[ -f "$1" ]] || { echo "Archive not found: $1" >&2; exit 1; }
  if [[ -e "$ARCHIVE" ]] && cmp -s "$1" "$ARCHIVE"; then
    echo "Using identical saved ACRIMA archive."
  elif [[ -e "$OUT/external_started.json" ]]; then
    echo "Do not replace the ACRIMA archive after scoring begins." >&2; exit 1
  else
    install -m 0600 -o "$ACCOUNT" -g "$(id -gn "$ACCOUNT")" "$1" "$ARCHIVE.partial"
    mv -- "$ARCHIVE.partial" "$ARCHIVE"
  fi
fi
[[ -f "$ARCHIVE" ]] || { echo "Supply the authorized original ACRIMA ZIP as the first argument." >&2; exit 1; }
for f in acrima_data.py evaluate_acrima.py; do
  if [[ -e "$OUT/external_started.json" ]] && ! cmp -s "$SRC/$f" "$APP/$f"; then
    echo "External evaluation already locked; refusing to replace $f" >&2; exit 1
  fi
  install -m 0644 "$SRC/$f" "$APP/$f"
done
install -d -m 0755 "$APP/tests"
install -m 0644 "$SRC/tests/test_acrima_data.py" "$APP/tests/"
as_user() { runuser -u "$ACCOUNT" -- env HOME="$STATE" TORCH_HOME="$STATE/torch-cache" "$@"; }
(cd "$APP"; as_user "$PY" -m unittest discover -s tests -p test_acrima_data.py -v)
threads=$(( $(nproc) / 2 ))
(( threads >= 1 )) || threads=1
if (( threads > 6 )); then threads=6; fi
as_user "$PY" "$APP/evaluate_acrima.py" --archive "$ARCHIVE" --data "$STATE/prepared_dataset" --experiment "$STATE/experiments" --threads "$threads"
echo "Reports are in $OUT"
