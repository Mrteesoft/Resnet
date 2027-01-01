# Glaucoma screening research prototype

Three frozen CPU-trained neural networks: ResNet50, DenseNet121 and
EfficientNet-B0. The app uses equal-weight soft voting, the original
validation-derived cutoff, and individual and fused Grad-CAM explanations.

**Research demonstration only. Not a clinically validated device, a medical
diagnosis, or a patient care tool.** Test on authorized research photographs
only. A low-concern result does not rule out glaucoma. Neither held-out test
dataset met the 90% sensitivity target.

## What is included

- Application and inference source code.
- Original checksum-verified trained model weights (about 133 MiB).
- Exact original model configuration and software requirements.
- Aggregate evaluation, training and explainability results.
- Research pipeline source code (no datasets, individual predictions or images).
- Setup, launch and automated smoke tests.

The ZIP does not contain the VPS login, training checkpoints, patient images,
a virtual environment, Python itself or third-party dependency wheels.
Please confirm the original datasets' research-use terms before distributing
trained weights. No source retinal images are redistributed.

## Run on a computer

Recommended: x86-64 Linux, Python 3.12 with venv support, 8 GB RAM or more,
at least 5 GB free disk space, and internet access for the first dependency
installation. On Windows, use Ubuntu in WSL2 with Python 3.12 installed.
This is a source-and-model package, not a standalone Windows executable.
Other operating systems and versions are not verified.

Extract the complete folder, open a terminal there and run:

```sh
python3.12 delivery_setup.py
python3.12 delivery_run.py
```

Open http://127.0.0.1:8501 in your browser. The app runs locally on your
computer; no GPU, paid API or access to the developer's VPS is required.
Internet is needed to obtain the exact pinned software packages during
setup; if a pinned wheel is unavailable, do not silently substitute it.
Do not discard the model_store folder.

Upload an authorized JPEG or PNG fundus photograph, choose Analyse image,
review the three model scores and the ensemble label/Grad-CAM explanation,
and use Clear session afterward. File validation does not confirm that the
image is suitable for glaucoma screening. Press Ctrl+C in the terminal to stop.

## Research evidence

The reports/ folder contains aggregate training and evaluation measurements,
including model-specific and ensemble results. The threshold was selected
on the primary validation set, not the held-out or ACRIMA images.
Grad-CAM randomization diagnostics include limitations and blank maps.
No evaluation results were changed to improve the prototype.

The research_pipeline/ folder contains the methods' source code; reproducing
training and evaluation requires separately authorized original datasets and
the training environment. The delivered app uses the included trained
weights and does not retrain.

The checksum manifest covers delivered files. On Linux, verify it with:

```sh
sha256sum -c SHA256SUMS
```

Do not share the package publicly or use it for medical decision-making.
