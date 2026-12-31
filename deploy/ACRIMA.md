# ACRIMA external evaluation

Use the audited 705-image ACRIMA mirror supplied by the project user:
https://www.kaggle.com/datasets/toaharahmanratul/acrima-dataset

Original authors' source: https://figshare.com/s/c2d31f850af14c5b5232.
The user-supplied mirror contains the original filename convention, 705
unique valid JPEGs, and matching class folders. Its image-set SHA-256 is
locked; container ZIP metadata may differ. The source ZIP was 23,961,177
bytes, SHA-256 dc714712cfecd2c3a129f9f888566ac8ea5ba855f5c003c7af5b01415b5d894b.
The Kaggle mirror lists its license as unknown; verify authorization for
research use under the original source terms before scoring. The mirror's
byte-for-byte identity with the original author archive was not verified.

Reference: Diaz-Pinto et al., *CNNs for automatic glaucoma assessment using
fundus images: an extensive validation*, BioMedical Engineering OnLine (2019),
doi:10.1186/s12938-019-0649-y.

Confirm the dataset access/reuse terms before obtaining it; no redistribution
is performed. Keep the original archive and related reports private.
The source link may be unavailable from some environments. The archive must
contain the original JPEGs (not another ZIP inside it); the naming convention
is `Im001_ACRIMA.jpg` = normal, `Im686_g_ACRIMA.jpg` = glaucoma
(documented in https://github.com/openmedlab/Awesome-Medical-Dataset/blob/main/resources/ACRIMA.md).
Unfamiliar image names or counts are rejected rather than guessed.
If the source bundle contains other datasets, only ACRIMA filenames are used.

Transfer the authorized original archive to the VPS privately, e.g.
`/root/ACRIMA.zip`. Then run:

```bash
cd ~/Resnet
git pull --ff-only
bash deploy/evaluate_acrima.sh /root/ACRIMA.zip
```

The script copies the source under `/var/lib/resnet-cpu/ACRIMA.zip` with private
permissions and runs the existing CPU environment under the service account.
If the archive already exists there, omit the argument.
It verifies the previous completed RIM-ONE DL test lock, weights, code and
unchanged validation thresholds. No model is trained or tuned on ACRIMA.
It verifies 705 JPEGs (309 normal and 396 glaucoma), the audited image-set
digest, original filename labels, unique IDs, and no exact byte or decoded RGB pixel matches within
ACRIMA or against the original locked RIM-ONE DL manifest. It uses the same
224x224 RGB transform, ImageNet normalization, three networks and equal
soft-voting as the held-out evaluation. Near duplicates, clinical quality,
and patient-level independence cannot be established by these checks.

Output directory: `/var/lib/resnet-cpu/experiments/acrima_evaluation/`

- `external_started.json`: original and external protocol, archive/code hashes
- `acrima_manifest.json`: validated image labels and hashes
- `external_predictions.json`: private image-level scores
- `external_summary.csv`: metrics and confusion matrices
- `external_report.json`: final metrics, fixed thresholds, ROC data, 95% CIs

Report the metrics for all three individual models and the ensemble, including
poor results. Confidence intervals use the same 2,000 stratified image-level
bootstrap replicates. Do not change thresholds or model selection after seeing
these results. A completed report is returned on repeat runs of the same
locked protocol. If interrupted, rerun the same command. Do not remove the
lock to change the model, archive or thresholds. This is external dataset
testing for a research screening prototype, not clinical validation.

Local unit tests exercise synthetic archives and the filename/label/count/
duplicate checks; model inference must be verified on the target server with
the actual authorized archive.
