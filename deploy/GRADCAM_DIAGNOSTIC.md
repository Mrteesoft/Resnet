# Supplemental blank-map diagnostic (no retraining)

The completed review had 16 cases and 384 comparisons. Visual inspection
showed 16 nonconstant fused trained maps and one blank trained DenseNet map
(rim-04-tn). The 48 fully randomized EfficientNet-B0 maps were constant.
Eleven classifier-head-only comparisons retained high positive similarity.
The original results and figures are immutable; the EfficientNet full
randomization rank correlation remains undefined.

Run from the repository on the existing VPS:

```bash
cd ~/Resnet
git pull --ff-only
bash deploy/diagnose_gradcam.sh
```

The script verifies the prior completed Grad-CAM lock, dataset and model
hashes, exact cases, and saved map arrays. It reproduces the identical
class-logit Grad-CAM computations and scores for all 16 trained EfficientNet
cases, the 48 full-randomization replicas using the original three seeds,
and the originally blank trained DenseNet case. It records raw feature,
gradient, channel weight, and signed CAM amplitude, positive activation
fraction and the post-ReLU resized map dynamic range.

An originally blank map can result from:

- No positive signal after ReLU.
- A positive but spatially constant map.
- Positive spatial variation at or below the original normalization floor
  of 1e-12.

The exploratory scale-free comparison rescales positive variations without
the absolute floor only to distinguish these possibilities. Such rescaling
can amplify very small or unreliable signals, so it is not a substitute
for the original sanity check and will never overwrite production maps,
locked metrics, or model weights. No clinical or anatomical validation is
inferred. Head-only flags remain part of the original review.

Output: `/var/lib/resnet-cpu/experiments/gradcam_diagnostic/`
- `diagnostic_summary.json`: aggregated classifications and raw ranges.
- `diagnostic_report.json`: all case-level observations and source hashes.

Local pure NumPy tests cover blank and near-zero map classification.
PyTorch architecture reproduction tests run on the target VPS before
the actual diagnostic.
