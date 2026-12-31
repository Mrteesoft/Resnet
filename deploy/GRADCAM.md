# Grad-CAM explainability review

After the completed RIM-ONE DL and ACRIMA evaluations, run on the same VPS:

```bash
cd ~/Resnet
git pull --ff-only
bash deploy/evaluate_gradcam.sh
```

Uses the same private weights, thresholds, image preprocessing and locked
evaluation files. Nothing is retrained or tuned. All original pipeline
checksums and the ACRIMA audit are verified first. The launcher runs numerical
tests and real-architecture smoke tests on untrained synthetic tensors before
attempting the case review. The local development environment did not have
PyTorch, so these architecture smoke tests must pass on the VPS.

## Method

- Choose up to two examples per ensemble confusion-matrix cell (true positive,
  true negative, false positive, false negative) independently for each
  dataset; fixed seed 42 plus dataset index, sorted image paths, random sampling
  without replacement. With existing outcomes this yields 16 cases, eight
  from each dataset. No cases are hand-picked using heatmaps.
- The common target for all networks is the ensemble's frozen threshold
  decision (normal or glaucoma). Use the class logit, the gradients at the final
  spatial feature tensor (ResNet50 layer4.2, DenseNet121 features.norm5,
  EfficientNet-B0 features.8), spatially averaged gradient channel weights,
  weighted feature sum and ReLU. Bilinearly resize to 224x224 and min-max
  normalize each map. Constant maps are zero and remain explicitly flagged.
- Average three normalized maps with equal weights, without rescaling the
  average. Overlay on the resized image. This fusion is a design heuristic,
  not the exact derivative of the ensemble probability. A warm color shows
  larger normalized activation, not clinical confidence or an abnormality.
- Verify every trained model's glaucoma score against the saved predictions
  (absolute tolerance 0.00005 for CPU batching differences). Check the ensemble
  screening decision is unchanged.
- For every case and class target, compare the trained maps with those from
  classifier-head-only randomized copies and independently fully initialized
  copies with no pretrained weights. Use three fixed seeds. The trained models
  are untouched. Compare Spearman rank correlation and mean absolute
  pixel difference for individual maps and fusion. Record undefined
  correlations/constant maps rather than inventing rank scores.
- A high-positive-similarity flag (rho >= 0.8) or any constant map warrants
  inspection. This is a pre-declared project review heuristic, not a universal
  pass/fail cutoff. Head-only and full randomization are a limited diagnostic,
  not the complete Adebayo et al. study; no training-label randomization.
  Interpret the full-network result alongside the head-only result.
- Review the actual figures, including both correctly and incorrectly
  classified cases. Do not describe a heatmap as proof of model correctness
  or localization of clinical disease. Do not treat the diagnostic flags as
  clinical validation or select thresholds/weights based on test heatmaps.

References:
- Selvaraju et al. (2017), Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization, doi:10.1109/ICCV.2017.74.
- Adebayo et al. (2018), Sanity Checks for Saliency Maps, NeurIPS 31.

## Private outputs

`/var/lib/resnet-cpu/experiments/gradcam_review/`

- `gradcam_summary.json`: selected case counts and descriptive sanity diagnostics.
- `gradcam_report.json`: locked full review with limitations and case metadata.
- `case_manifest.json`: paths, decisions, saved and reproduced scores.
- `sanity_comparisons.csv`: every map comparison by case, model, stage and seed.
- `cases/*_gradcam.png`: original plus the three heatmap overlays and fused map.
- `cases/*_randomization.png`: trained vs head and full randomization overlays
  for each architecture and the ensemble for the first seed.
- `cases/*_maps.npz`: float map arrays for all stages and seeds.

Each file is private to the training service; do not commit figures, weights,
retinal images or individual predictions publicly. A completed run is reused.
An interrupted run reuses the exact same deterministic selections and protocol;
all files are written atomically. If a problem is reported, preserve the lock
and contact the developer rather than deleting it. Visual review is required
before prototype deployment.

To display summary only:

```bash
cat /var/lib/resnet-cpu/experiments/gradcam_review/gradcam_summary.json
```
