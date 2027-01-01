# Private research prototype

This is the Chapter Three single-page demonstration. It accepts authorized
research JPEG/PNG fundus images, previews the decoded image, applies the
three frozen classifiers and equal-weight vote, and displays the frozen
screening label, scores, individual Grad-CAM maps and fused heatmap.
The original training and evaluation are not repeated or overwritten.

**Research use only.** The ensemble did not reach the 90% sensitivity
validation target on either held-out dataset. The scores are not calibrated
clinical probabilities; a low-concern label cannot rule out disease.
Grad-CAM visualizations are not evidence of correct disease localization.
Randomization and blank-map diagnostic limitations remain part of the study.
Do not use this app for patient care or upload identifiable patient images.

## Install on the completed CPU VPS

```sh
cd ~/Resnet
git pull --ff-only
bash deploy/install_prototype.sh
```

Run as root on the same systemd VPS that produced all 21 training jobs,
the RIM-ONE DL/ACRIMA evaluations and the Grad-CAM diagnostic.
Internet access to Python package repositories is needed for the UI packages.
Installation checks the locked artifacts and code, copies only three
checksum-verified model exports and the configuration, and creates a new
unprivileged service, `resnet-prototype.service`. It uses an isolated UI virtual environment. A per-request subprocess
receives original image bytes through stdin and runs only in the existing
read-only, frozen ML interpreter. Results return through stdout, without
intermediate image files. This avoids dependency conflicts such as Pillow
13 versus Streamlit's supported Pillow versions. The installer runs
validation tests, a trained-model smoke test, a cross-runtime pipe test and
a Streamlit initial-render test. It binds to loopback only on TCP 8501, with at most 4
CPU threads and 4 GiB RAM for the service.

The upload, decoded pixels and results exist in session memory. The app does
not write them to disk, cache them globally, send them to another inference
provider or expose the original dataset. Clear Session resets the upload and
results. Streamlit may retain session buffers briefly after disconnection;
do not treat this as a clinical data handling system.

## View through a private SSH tunnel

Use local SSH port-forwarding in your SSH client: local port 8501, remote
destination 127.0.0.1, remote port 8501, using the existing VPS connection.
From a separate desktop terminal, for example:

```sh
ssh -N -L 8501:127.0.0.1:8501 your-vps-user@your-vps-host
```

While the tunnel is open, use the browser on that device to visit
`http://127.0.0.1:8501`. Keep the tunnel private; do not bind the service
to a public interface, open the firewall port, or publish via a public proxy.
The prototype has no independent authentication.

## Service management

```sh
systemctl status resnet-prototype --no-pager
journalctl -u resnet-prototype -n 60 --no-pager
curl -fsS http://127.0.0.1:8501/_stcore/health
systemctl stop resnet-prototype
systemctl start resnet-prototype
```

After deployment, test using an authorized non-identifiable research image
and check the result, score, heatmap selection, invalid uploads and session
clear. The synthetic smoke test validates wiring, not clinical performance.
Do not modify the threshold or train on the external evaluation set.
