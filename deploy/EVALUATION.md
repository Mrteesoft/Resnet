# Ensemble validation and independent evaluation

Use the completed CPU experiment. The existing exports and training scripts remain unchanged. No retraining or model download is required.

From the updated repository on the VPS:

```bash
cd ~/Resnet
git pull --ff-only
bash deploy/evaluate_cpu.sh calibrate
```

The calibration command verifies all three exported weight checksums against the completed training status, verifies the original manifest, and predicts only the 62 validation images. It averages the three glaucoma probabilities with equal weights and selects the greatest threshold that achieves at least 90% sensitivity on these validation images. For comparison, each individual model has its own threshold selected by the same rule. The threshold is a screening cutoff, not a calibration of the probabilities themselves. At 23 validation glaucoma images this means at least 21 detected.

The command writes the private validation report, validation predictions, and model configuration to:

```
/var/lib/resnet-cpu/experiments/evaluation/
  calibration.json
  validation_predictions.json
  model_config.json
```

Review the validation output before proceeding. No test images are read during calibration. The calibration file and exact models/software/code are locked for the test phase. This evaluation does not change the previously selected architectures, weights or learning rates.

When ready to evaluate once:

```bash
bash deploy/evaluate_cpu.sh test
```

The second phase evaluates all three individual classifiers and their ensemble on the exact same 174 hospital-held-out images using the frozen thresholds. It reports sensitivity, specificity, accuracy, precision, F1, ROC-AUC, confusion matrices (rows true normal/glaucoma, columns predicted normal/glaucoma), ROC points and 95% percentile bootstrap confidence intervals (2,000 stratified image resamples, fixed thresholds). An undefined precision is reported as null rather than an invented number. The private report includes individual predictions for later heatmap analysis. The test target sensitivity is not guaranteed; do not change a threshold after seeing the test results.

```
/var/lib/resnet-cpu/experiments/evaluation/
  test_summary.csv
  test_report.json
  test_predictions.json
```

A completed test report is reused on subsequent runs instead of scoring the test images again. An interrupted run can restart only with the exact same locked calibration. Do not delete the lock to tune the model. Keep the 174 test images, training artifacts and predictions private; these are research results, not clinical validation. Image-level bootstrap assumes independent images; patient-level independence is not established. ACRIMA external evaluation and Grad-CAM sanity checks remain separate.

The launcher installs only new evaluation code into the existing virtual environment's application directory; it does not modify the training pipeline or the models. Local metric tests are run before evaluation. The full pretrained-network scoring is verified on the target VPS.
