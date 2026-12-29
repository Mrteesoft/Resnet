# Extended CPU training on your VPS

This is a separate experiment; the original Colab checkpoints and training code
remain unchanged. Use Linux with systemd, Python 3.11+, 8 GiB or more RAM and
at least 15 GiB free on the installation and data filesystems. Run as root or
with sudo. No GPU is required. Review the install script first.

## Deploy

```bash
git clone https://github.com/Mrteesoft/Resnet.git
cd Resnet
bash deploy/install_cpu.sh
```

This downloads the exact authorized RIM-ONE DL archive from the source supplied
by the project, checks its SHA-256, reconstructs the original manifest, and
starts the service. The archive is not pushed to GitHub. If Google Drive direct
download fails, transfer your original ZIP to the VPS privately and run
`bash deploy/install_cpu.sh /path/to/RIM-ONE_DL_images.zip` instead. If Python or
venv is missing, install Python >= 3.11 and the matching venv package for your
distribution. The install script does not change SSH, firewall, reverse proxy,
or other applications; it creates a dedicated unprivileged service user, a
virtualenv under /opt/resnet-cpu and private data under /var/lib/resnet-cpu.

The service defaults to a CPU quota of approximately 60% of logical CPU capacity,
a matching conservative thread count, and memory limit of 60% of RAM capped at
16 GiB. It starts on reboot, restarts after transient failures (up to three per
hour), and exits on success. Review host resources before increasing limits.
If a job fails consistently, inspect logs rather than repeatedly restarting.

```bash
systemctl status resnet-cpu --no-pager
journalctl -u resnet-cpu -f
cat /var/lib/resnet-cpu/experiments/status.json
cat /var/lib/resnet-cpu/experiments/progress.json
```

Ctrl+C exits the log viewer, not the service. Pause using
`systemctl stop resnet-cpu`; resume with `systemctl start resnet-cpu`.
On SIGTERM it attempts to finish the current epoch and save; if forced to stop
before completion, it resumes from the last valid checkpoint. If the VPS is
rebooted, it automatically resumes. A fully completed experiment is skipped.
Do not run a second instance concurrently; the output directory is locked.

## Experimental design

- Original 249 fitting images: two initial learning rates (1e-4 and 3e-5)
  through **three-fold stratified cross-validation** for each architecture
  (six jobs per architecture). The original 62 validation images are excluded
  from cross-validation and used to monitor final refits.
- Each fold fine-tunes its own ImageNet-pretrained network from scratch (transfer
  learning, not randomized initialization). The optimizer is Adam, with weighted
  cross-entropy, batch size 16, train-only augmentation and 224x224 ImageNet
  normalization. Early stopping is driven by validation loss (patience 20,
  maximum 100 epochs per job), matching the project design. The CV candidate
  with highest mean AUC at the lowest-validation-loss checkpoint wins; ties
  use lower mean validation loss. Final refits use the original 249 and 62.
- 3 architectures x (2 candidates x 3 folds + 1 final refit) = 21 jobs,
  at most 2,100 epochs. The elapsed time depends on CPU resources and early
  stopping. The first epoch's logged duration is a useful benchmark; there is
  no guarantee of completion in a particular number of days.
- Original 174 hospital-based test images are **never scored or read by this
  training program**. Setup verifies the original dataset and split integrity.
  CV partitions are image-level only; near-duplicate/patient overlap remains
  unverified. The small dataset makes overfitting possible. More epochs do not
  guarantee higher AUC. The older Colab runs were a baseline selected on AUC and
  AdamW; this extended protocol selects checkpoints by loss and uses Adam.
- Every completed epoch stores weights, optimizer, scheduler, history and best
  weights in an atomic checkpoint. The two newest are kept to recover from a
  corrupt file. Completed CV jobs retain full metrics and discard their
  weight checkpoints to reduce disk usage. Three final refits retain weights
  and recovery checkpoints. The run refuses incompatible code, data or package
  versions. Do not upgrade packages or edit experiment files while it runs.
- Results are saved privately under /var/lib/resnet-cpu/experiments:
  experiment.json (settings/checksums), status.json (completed jobs/model
  metrics), progress.json (last epoch), jobs/ (fold/final histories),
  exports/resnet50.pt, exports/densenet121.pt, exports/efficientnet_b0.pt
  (best final state_dict weights). No patient data or model files are posted
  to GitHub. Keep backups on authorized storage.
- Do not evaluate the held-out test repeatedly. Once training and validation-only
  candidate selection are complete, the next phase is ensemble threshold
  calibration on the original 62 validation images (target sensitivity 0.90),
  final test evaluation, Grad-CAM and the prototype. This training service does
  not implement those later stages or establish clinical validity.

## Local checks

```bash
python -m unittest discover -s tests -v
bash -n deploy/install_cpu.sh
```

The unit tests check fold stratification/coverage and selection. Full CPU model
training and systemd deployment must be verified on the target VPS.
