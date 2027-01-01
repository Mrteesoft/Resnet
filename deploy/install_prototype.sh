#!/usr/bin/env bash
# Install only the private, research-only inference service.
set -Eeuo pipefail
umask 077
[[ $EUID -eq 0 && $# -eq 0 ]] || { echo "Usage: sudo bash deploy/install_prototype.sh" >&2; exit 1; }
SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN=/opt/resnet-cpu
STATE=/var/lib/resnet-cpu
EXP="$STATE/experiments"
TRAIN_PY="$TRAIN/.venv/bin/python"
APP=/opt/resnet-prototype
APPSTATE=/var/lib/resnet-prototype
ACCOUNT=resnet-demo
UNIT=resnet-prototype.service
PY="$APP/.ui-venv/bin/python"
exec 9>/run/lock/resnet-prototype-install.lock
flock -n 9 || { echo "Another prototype installation is running." >&2; exit 1; }
[[ -x "$TRAIN_PY" && -f "$EXP/gradcam_diagnostic/diagnostic_report.json" ]] || {
  echo "Complete the CPU experiment, evaluations and Grad-CAM diagnostic first." >&2; exit 1;
}
if systemctl is-active --quiet resnet-cpu.service; then
  echo "The CPU training service must finish before installation." >&2; exit 1
fi
if systemctl is-active --quiet "$UNIT"; then
  echo "Prototype is already running. Use systemctl status $UNIT." >&2; exit 1
fi
if ss -H -ltn 'sport = :8501' | grep -q .; then
  echo "Port 8501 is occupied. No service was stopped or replaced." >&2; exit 1
fi
# Do not alter the sources that produced the original reports.
for f in train.py workflow.py preprocess_dataset.py ensemble_metrics.py evaluate_ensemble.py acrima_data.py evaluate_acrima.py gradcam.py explain_metrics.py evaluate_gradcam.py cam_diagnostic_metrics.py diagnose_gradcam.py; do
  cmp -s "$SRC/$f" "$TRAIN/$f" || { echo "Locked research source differs: $f" >&2; exit 1; }
done
# Read the existing completed artifacts, lint the protocol, and copy only the
# three frozen exports and minimal metadata into a distinct protected store.
if ! getent passwd "$ACCOUNT" >/dev/null; then
  useradd --system --user-group --home-dir "$APPSTATE" --shell /usr/sbin/nologin "$ACCOUNT"
fi
GROUP="$(id -gn "$ACCOUNT")"
install -d -o root -g root -m 0755 "$APP" "$APP/tests" "$APP/.streamlit"
install -d -o "$ACCOUNT" -g "$GROUP" -m 0700 "$APPSTATE"
for f in prototype_app.py prototype_core.py prototype_client.py prototype_worker.py prototype_engine.py prototype_smoke.py package_prototype.py train.py workflow.py preprocess_dataset.py gradcam.py explain_metrics.py; do
  install -o root -g root -m 0644 "$SRC/$f" "$APP/$f"
done
install -o root -g root -m 0644 "$SRC/tests/test_prototype_core.py" "$SRC/tests/test_prototype_client.py" "$APP/tests/"
install -o root -g root -m 0644 "$SRC/.streamlit/config.toml" "$APP/.streamlit/config.toml"
stage="$(mktemp -d "$APP/model-store.XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
env PYTHONPATH="$TRAIN" PYTHONDONTWRITEBYTECODE=1 "$TRAIN_PY" "$APP/package_prototype.py" \
  --experiment "$EXP" --data "$STATE/prepared_dataset" --archive "$STATE/ACRIMA.zip" --store "$stage"
chown -R "root:$GROUP" "$stage"
chmod 0750 "$stage"
chmod 0440 "$stage"/*
if [[ -e "$APP/model_store" ]]; then
  [[ -d "$APP/model_store" && ! -L "$APP/model_store" ]] || { echo "Unexpected model store." >&2; exit 1; }
  for f in prototype_config.json resnet50.pt densenet121.pt efficientnet_b0.pt; do
    cmp -s "$stage/$f" "$APP/model_store/$f" || { echo "Existing model store differs: $f" >&2; exit 1; }
  done
else
  mv -- "$stage" "$APP/model_store"
fi
# Fresh UI-only venv. Do not reuse the failed v1 .venv with its .pth
# import of the locked ML runtime. Pillow versions may differ across the two
# processes; original image decoding and all ML use TRAIN_PY exclusively.
umask 022
if [[ ! -x "$PY" ]]; then
  "$TRAIN_PY" -m venv "$APP/.ui-venv"
fi
(cd "$APP"; "$PY" -m pip install --disable-pip-version-check --no-cache-dir 'streamlit==1.54.0'; "$PY" -m pip check)
"$PY" -c 'import importlib.util; assert importlib.util.find_spec("torch") is None, "UI environment unexpectedly imports torch"'
umask 077
threads=$(( $(nproc) / 3 ))
(( threads >= 1 )) || threads=1
(( threads <= 4 )) || threads=4
as_app() { runuser -u "$ACCOUNT" -- env HOME="$APPSTATE" PYTHONDONTWRITEBYTECODE=1 RESNET_PROTOTYPE_STORE="$APP/model_store" RESNET_PROTOTYPE_PYTHON="$TRAIN_PY" RESNET_PROTOTYPE_THREADS="$threads" OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" STREAMLIT_BROWSER_GATHER_USAGE_STATS=false "$@"; }
# Ensure the inference account cannot read the training dataset.
as_app test ! -r "$STATE/prepared_dataset/manifest.csv"
(
  cd "$APP"
  as_app "$PY" -m unittest discover -s tests -p 'test_prototype_*.py' -v
  as_app "$TRAIN_PY" prototype_smoke.py --store "$APP/model_store" --threads "$threads"
  as_app "$PY" - <<'PIPE_TEST'
import io
import os
from PIL import Image
from prototype_client import WorkerClient
buf = io.BytesIO()
Image.new("RGB", (224, 224), (80, 40, 20)).save(buf, format="PNG")
client = WorkerClient(os.environ["RESNET_PROTOTYPE_PYTHON"], os.environ["RESNET_PROTOTYPE_STORE"], int(os.environ["RESNET_PROTOTYPE_THREADS"]))
result = client.analyse(buf.getvalue())
assert result["preview"].size == (224, 224)
assert abs(result["threshold"] - 0.6649337808291117) < 1e-12
print("UI-to-frozen-runtime pipe integration passed (synthetic input only).")
PIPE_TEST
  as_app "$PY" - <<'PYTEST'
from streamlit.testing.v1 import AppTest
app = AppTest.from_file("prototype_app.py", default_timeout=40).run()
assert not app.exception, str(app.exception)
assert app.title[0].value == "Glaucoma screening"
assert app.button[0].disabled
print("Streamlit initial UI test passed.")
PYTEST
)
cat > "/etc/systemd/system/$UNIT" <<SERVICE
[Unit]
Description=Glaucoma private research prototype
After=network.target
StartLimitIntervalSec=300
StartLimitBurst=3

[Service]
Type=simple
User=$ACCOUNT
Group=$GROUP
WorkingDirectory=$APP
Environment=HOME=$APPSTATE
Environment=RESNET_PROTOTYPE_STORE=$APP/model_store
Environment=RESNET_PROTOTYPE_PYTHON=$TRAIN_PY
Environment=RESNET_PROTOTYPE_THREADS=$threads
Environment=STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=OMP_NUM_THREADS=$threads
Environment=MKL_NUM_THREADS=$threads
ExecStart=$PY -m streamlit run $APP/prototype_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
Restart=on-failure
RestartSec=5
CPUQuota=$((threads*100))%
MemoryMax=4096M
Nice=5
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
PrivateDevices=true
UMask=0077
ReadWritePaths=$APPSTATE
InaccessiblePaths=$STATE
[Install]
WantedBy=multi-user.target
SERVICE
chmod 0644 "/etc/systemd/system/$UNIT"
systemctl daemon-reload
systemctl enable --now "$UNIT"
ready=0
for _ in $(seq 1 30); do
  if curl -fsS --max-time 2 http://127.0.0.1:8501/_stcore/health | grep -qx ok; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" != 1 ]] || ! systemctl is-active --quiet "$UNIT"; then
  echo "Prototype health check did not pass; inspect journalctl -u $UNIT -n 60 --no-pager" >&2
  exit 1
fi
# Refuse an unexpected public listener. This installer never opens firewall ports.
listeners="$(ss -H -ltn 'sport = :8501' | awk '{print $4}')"
if [[ "$listeners" != "127.0.0.1:8501" ]]; then
  systemctl stop "$UNIT"
  echo "Unexpected listen address; stopped the prototype." >&2; exit 1
fi
echo "Prototype ready: http://127.0.0.1:8501 (private SSH tunnel only)."
echo "Research use only; no patient care or public clinical release."
