# Resumable glaucoma screening research

Fine-tune ResNet50, DenseNet121 and EfficientNet-B0 in sequence on the verified
RIM-ONE DL hospital split (249 train / 62 validation / 174 held-out test).
Research prototype only; not clinical diagnosis.

## Start free GPU training

**Kaggle**: use [Kaggle](https://www.kaggle.com/code), create a private notebook
with a GPU accelerator and Internet enabled. Import `notebooks/kaggle_training.ipynb`
from this repository. Attach your own permitted private input containing
`RIM-ONE_DL_images.zip` (or use the official download in the notebook if allowed).
Run the setup/check cell, then choose Save Version > Save & Run All with GPU.
The run trains up to five total epochs or approximately 60 minutes, whichever
comes first; it stops between epochs. Check its completed output and
`checkpoints/status.json`. Before the next run, attach the previous **successful**
notebook output as an input (or otherwise copy its checkpoint directory into the
new session), and set PREVIOUS_CHECKPOINTS to that directory. Run again.
Kaggle's working directory is not persistent across clean sessions; do not assume
a killed/failed session has published outputs. Keep the last successful output
until the new one is verified. Do not run concurrent sessions of the same experiment.
Free GPU quotas apply. Keep notebook, data and outputs private.

**Colab**: open [the notebook](https://colab.research.google.com/github/Mrteesoft/Resnet/blob/main/notebooks/colab_training.ipynb)
and select Runtime > Change runtime type > GPU. Copy the notebook to your Drive.
Put the original ZIP inside My Drive/Resnet; approve the Drive mount when prompted.
Run all cells. Checkpoints are written to My Drive/Resnet/checkpoints after every
completed epoch, not just at notebook shutdown. Reconnect and run the same cells
after GPU access becomes available. Cloud filesystem writes can fail or be
interrupted; retain the two newest checkpoints and verify output. No guarantees
of continuous execution, automatic quota renewal or background operation on free Colab.

## Local/GPU server

Use Python 3.11 or newer and install a compatible CUDA build of PyTorch >= 2.4
and torchvision for your GPU. Hosted notebooks normally already include these.

```bash
git clone https://github.com/Mrteesoft/Resnet.git
cd Resnet
python -m pip install -r requirements.txt
# Place the authorized original ZIP locally. Never commit it.
python setup_data.py RIM-ONE_DL_images.zip prepared_dataset
python preprocess_dataset.py
python train.py --data prepared_dataset --checkpoints checkpoints --epochs-per-session 5 --max-minutes 60
```

To continue, rerun the last command with the **same** checkpoint directory.
Use a new checkpoint directory only for a fresh experiment. A GPU is required
by default; `--device cpu` is available for local debugging but not recommended
for the full experiment. Don't mix CPU and GPU checkpoint configurations.

## Reproducibility and checkpoints

- Original archive and reconstructed manifest SHA-256 are verified against the
  previous data-preparation result. If a checksum differs, stop rather than
  training on a silently altered split.
- Training uses 224x224 RGB, ImageNet normalization, train-only augmentation,
  weighted cross entropy, AdamW, initial LR 1e-4, batch size 16, up to 30 epochs
  per model, early stopping after seven epochs without an improvement in validation
  ROC-AUC, learning-rate reduction on validation loss and CUDA mixed precision.
  These are starting hyperparameters, not established optimal values.
- Each epoch saves current and best model weights, optimizer, learning-rate
  scheduler, AMP scaler, epoch, configuration and history. The two latest
  complete files per model are retained. If the newest is unreadable, the
  previous valid compatible checkpoint is used. The interrupted epoch may repeat.
- A model is skipped only once its checkpoint marks it complete. Completed
  models keep their best validation weights in the checkpoint. Session budget
  is cumulative across models; the time cap is approximate (epoch boundaries).
- Resume uses per-epoch deterministic seeds and rejects changes to data, model
  hyperparameters and PyTorch/torchvision versions. GPU numerical behavior can
  still vary. Keep the same software versions across sessions.
- Checkpoint files should be loaded only from your trusted private training runs.
  The held-out test partition is not used for model selection or scored here.
- `status.json` shows progress; each model's `history.json` shows training and
  validation metrics. Ensemble, final test evaluation, Grad-CAM and clinical
  validation are separate future stages.

The original retinal images are intentionally excluded from this public repository
due to RIM-ONE DL's licensing restrictions. Do not upload raw images or checkpoints
to public outputs. Use only authorized sources for research. Exact duplicate checks
do not establish patient-level independence, near-duplicate absence or clinical quality.

## Tests

```bash
python -m unittest discover -s tests -v
```

These unit tests cover session limits, checkpoint rotation, recovery and an
interrupted write. Run the real GPU notebook to verify end-to-end model training.

## Extended CPU experiment (VPS)

For continuous CPU training independent of Colab, follow
[the VPS deployment guide](deploy/CPU_TRAINING.md). The separate service runs
21 resumable CV/final-refit jobs, keeps the 174-image test set untouched, and
exports the best final weights privately. The original GPU workflow is unchanged.

## Evaluate the completed CPU ensemble

Follow [the ensemble evaluation guide](deploy/EVALUATION.md). Calibrate the
screening cutoff using only the 62 validation images, review the locked report,
then explicitly run the one-time held-out test evaluation.

## External ACRIMA evaluation

After the RIM-ONE DL held-out evaluation, follow the
[ACRIMA external evaluation guide](deploy/ACRIMA.md). The same frozen models
and validation thresholds are tested on the 705 original ACRIMA images;
no model or threshold is adjusted on this dataset.

## Explainability and sanity checks

After both evaluations have completed, run the
[Grad-CAM explainability review](deploy/GRADCAM.md) on the VPS. The pipeline
explains selected correct and incorrect cases, fuses three maps and compares
trained maps against randomized model copies without changing the exports.

For the blank-map follow-up after visual inspection, use the
[Grad-CAM diagnostic guide](deploy/GRADCAM_DIAGNOSTIC.md).
This supplementary audit does not replace previous explainability results.

## Private research prototype

After the completed Grad-CAM diagnostic, follow the
[private Streamlit deployment guide](deploy/PROTOTYPE.md). The app uses
the frozen three-model ensemble and Grad-CAM in memory, with no clinical
release and access via a private SSH tunnel only.

## Deliver the standalone research application

On the completed VPS, while the private prototype service is running:

```sh
cd ~/Resnet
git pull --ff-only
python3 export_delivery.py
```

The exporter checks the live health endpoint and reproduces the locked scores
for two existing research cases (implementation parity, not retraining or
new clinical validation). It writes a privately permissioned
`/root/glaucoma-research-prototype.zip` containing verified model exports,
app and research source, aggregate reports, pinned dependency requirements
and local setup instructions. No dataset images, per-image evaluation rows,
training checkpoints, VPS credentials or environment directories are copied.
The recipient needs x86-64 Linux (or WSL2) with Python 3.12 and first-time
internet access for dependencies. Review research-use permissions before
sharing the trained weights.
