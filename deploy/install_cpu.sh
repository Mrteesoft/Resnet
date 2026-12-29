#!/usr/bin/env bash
# Install a dedicated CPU experiment service on a systemd Linux VPS.
# Run from a trusted checkout: sudo bash deploy/install_cpu.sh [original-zip-path]
set -Eeuo pipefail
umask 077

if [[ $EUID -ne 0 ]]; then echo "Run as root (or use sudo)." >&2; exit 1; fi
if [[ $# -gt 1 ]]; then echo "Usage: $0 [path/to/RIM-ONE_DL_images.zip]" >&2; exit 1; fi
SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
APP=/opt/resnet-cpu
STATE=/var/lib/resnet-cpu
VENV="$APP/.venv"
ACCOUNT=resnet-train
UNIT=resnet-cpu.service
ZIP="$STATE/RIM-ONE_DL_images.zip"
ZIP_SHA=85aed5f95c794f52d11b6ed953032108a66576ffcff4b587365df467491b603d
MANIFEST_SHA=511755d6be60775d5d0ff7720330c7c2902622dcaade11cca0a67fed2b9ef758
if [[ "$(ps -p 1 -o comm=)" != systemd ]]; then echo "This installer requires Linux with systemd." >&2; exit 1; fi
if systemctl is-active --quiet "$UNIT"; then echo "Training is already running; inspect systemctl status $UNIT instead."; exit 1; fi
for c in getent useradd runuser install sha256sum nproc df free; do command -v "$c" >/dev/null || { echo "Missing required command: $c"; exit 1; }; done
PY=""
for p in python3 python3.12 python3.11 python3.13; do
  if command -v "$p" >/dev/null && "$p" -c 'import sys; assert sys.version_info >= (3,11)' >/dev/null 2>&1; then PY="$(command -v "$p")"; break; fi
done
if [[ -z "$PY" ]]; then echo "Install Python 3.11+ and its venv package first." >&2; exit 1; fi
# Reserve ample resources for checkpoint rotation, model weights and environment.
for path in /opt /var/lib; do
  avail="$(df -Pk "$path" | awk 'END {print $4}')"
  if (( avail < 15728640 )); then echo "Need at least 15 GiB free on $path for a fresh installation." >&2; exit 1; fi
done
cores="$(nproc)"
threads=$(( cores * 60 / 100 ))
(( threads >= 1 )) || threads=1
quota=$(( cores * 60 ))
ram_mb="$(free -m | awk '/^Mem:/ {print $2}')"
if (( ram_mb < 8192 )); then echo "At least 8 GiB RAM recommended for this service; not starting automatically." >&2; exit 1; fi
memory_mb=$(( ram_mb * 60 / 100 ))
(( memory_mb <= 16384 )) || memory_mb=16384
echo "Detected $cores logical CPUs, ${ram_mb} MiB RAM."
echo "Default limits: $threads torch threads, CPUQuota=${quota}%, MemoryMax=${memory_mb}M."

if ! getent passwd "$ACCOUNT" >/dev/null; then
  useradd --system --user-group --home-dir "$STATE" --shell /usr/sbin/nologin "$ACCOUNT"
fi
group="$(id -gn "$ACCOUNT")"
install -d -m 0755 "$APP"
install -d -m 0700 -o "$ACCOUNT" -g "$group" "$STATE"
# Never silently change the code under an existing experiment.
for file in cpu_experiment.py cpu_plan.py train.py workflow.py preprocess_dataset.py prepare_dataset.py setup_data.py requirements.txt; do
  if [[ -f "$STATE/experiments/experiment.json" && -f "$APP/$file" ]] && ! cmp -s "$SRC/$file" "$APP/$file"; then
    echo "Existing experiment uses different code ($file). Refusing overwrite." >&2; exit 1
  fi
  install -m 0644 "$SRC/$file" "$APP/$file"
done
# The environment is read-only to the non-root service, but must be traversable.
umask 022
if [[ ! -x "$VENV/bin/python" ]]; then
  "$PY" -m venv "$VENV" || { echo "Install the Python venv package matching $PY and rerun." >&2; exit 1; }
fi
if [[ ! -f "$STATE/experiments/experiment.json" ]]; then
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  "$VENV/bin/python" -m pip install -r "$APP/requirements.txt" gdown
fi
umask 077
as_user() { runuser -u "$ACCOUNT" -- env HOME="$STATE" TORCH_HOME="$STATE/torch-cache" "$@"; }
as_user "$VENV/bin/python" -c 'import torch, torchvision, sklearn; from PIL import Image; print(torch.__version__, torchvision.__version__); assert torch.version.cuda is None'
install -d -m 0755 "$APP/tests"
install -m 0644 "$SRC/tests/test_cpu_plan.py" "$SRC/tests/test_cpu_training.py" "$APP/tests/"
echo "Testing CPU training, checkpoint resume and final weight export with synthetic images..."
(cd "$APP"; as_user "$VENV/bin/python" -m unittest discover -s tests -v)
if [[ ! -f "$ZIP" ]]; then
  if [[ $# -eq 1 ]]; then
    [[ -f "$1" ]] || { echo "Archive not found: $1" >&2; exit 1; }
    install -m 0600 -o "$ACCOUNT" -g "$group" "$1" "$ZIP.partial"
  else
    echo "Downloading the original dataset privately from the provided Google Drive source..."
    as_user "$VENV/bin/gdown" 1teYi_smpLiNZNJcTWdxXgKKLW2fkUQr4 -O "$ZIP.partial"
  fi
  printf '%s  %s\n' "$ZIP_SHA" "$ZIP.partial" | sha256sum -c - || { echo "Original archive checksum failed. Supply the exact ZIP." >&2; exit 1; }
  mv -f -- "$ZIP.partial" "$ZIP"
fi
printf '%s  %s\n' "$ZIP_SHA" "$ZIP" | sha256sum -c -
if [[ ! -d "$STATE/prepared_dataset" ]]; then
  staging="$(mktemp -d "$STATE/prepared.XXXXXX")"
  chown "$ACCOUNT:$group" "$staging"
  as_user "$VENV/bin/python" "$APP/setup_data.py" "$ZIP" "$staging"
  mv -- "$staging" "$STATE/prepared_dataset"
fi
printf '%s  %s\n' "$MANIFEST_SHA" "$STATE/prepared_dataset/manifest.csv" | sha256sum -c -

# Freeze the defaults in a local service file. Do not expose data via a web port.
cat > "/etc/systemd/system/$UNIT" <<EOF
[Unit]
Description=Resnet extended CPU glaucoma research training
Wants=network-online.target
After=network-online.target
StartLimitIntervalSec=3600
StartLimitBurst=3

[Service]
Type=simple
User=$ACCOUNT
Group=$group
WorkingDirectory=$APP
Environment=HOME=$STATE
Environment=TORCH_HOME=$STATE/torch-cache
Environment=PYTHONUNBUFFERED=1
Environment=OMP_NUM_THREADS=$threads
Environment=MKL_NUM_THREADS=$threads
ExecStart=$VENV/bin/python $APP/cpu_experiment.py --data $STATE/prepared_dataset --output $STATE/experiments --threads $threads
Restart=on-failure
RestartSec=60
TimeoutStopSec=1800
KillSignal=SIGTERM
Nice=10
CPUQuota=${quota}%
MemoryMax=${memory_mb}M
UMask=0077
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths=$STATE

[Install]
WantedBy=multi-user.target
EOF
chmod 0644 "/etc/systemd/system/$UNIT"
systemctl daemon-reload
systemctl enable --now "$UNIT"
echo "Training service started. Inspect: systemctl status $UNIT --no-pager"
echo "Follow logs: journalctl -u $UNIT -f"
echo "Progress: cat $STATE/experiments/status.json"
