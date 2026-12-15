# abd_xray_resnet

Code and trained weights for **"Pose-Aware Deep Learning for Bowel Obstruction and Pneumoperitoneum on Adult Abdominal
Radiographs: Temporal Validation Against CT and Report Reference Standards"** (Diagnostic and Interventional Radiology, under review).

Three ResNet-50 classifiers are applied in sequence:

1. **Position classifier** (`erect` / `supine`)
2. **Erect model** (`free_air` / `normal` / `obstruction`) for erect radiographs
3. **Supine model** (`normal` / `obstruction`) for supine radiographs

The models were trained on 14,730 radiographs (2016–2022, patient-level split) and are released exactly as used for the
temporal validation on 2023 radiographs in the paper. No retraining or threshold tuning was done after development.

## Installation

```bash
git clone https://github.com/Junggupark/abd_xray_resnet
cd abd_xray_resnet
pip install -r requirements.txt
# download the three .pth files from the v1.0 release into weights/ and verify
(cd weights && sha256sum -c SHA256SUMS)
```

Tested with Python 3.10, PyTorch 2.5.1 / torchvision 0.20.1 (training) and PyTorch 2.3.1 (inference).

## Inference

```bash
python -m abdxr.infer --weights weights/ --input /path/to/dicom_or_png --out predictions.csv
# force a position and skip the position classifier
python -m abdxr.infer --weights weights/ --input img.dcm --pose supine
```

Input: DICOM files or 16-bit PNG/TIFF exports of the stored pixel values. The preprocessing applied before the network
(`abdxr/preprocess.py`) is the one used for training and all evaluations: clip to 0–4095, scale to 8 bit, invert if the
mean pixel value is ≥127 so that air is dark, resize to 512×512 (LANCZOS), replicate to 3 channels, ImageNet normalisation.

**Use the original-resolution pixel data.** Feed the DICOM, or a lossless export of the full stored pixel matrix
(for example 3028×3028 at 12 bit), directly to the pipeline so that the single LANCZOS resize to 512×512 is the only
resampling step. Images that were first downsampled to an intermediate size (for example 1024×1024) and then
resized again give different predictions: in an internal check on 120 images, 26 changed their obstruction probability
by more than 0.05 (maximum 0.59) after an intermediate 1024-pixel step, whereas original-resolution inputs reproduced
the recorded probabilities to four decimals. Lossy formats (JPEG, 8-bit window-levelled screenshots) are not supported.

Output columns: `file, pose_pred, p_erect, p_supine, model, pred_label, p_free_air, p_normal, p_obstruction`
(`p_free_air` is empty for supine images because the supine model has no pneumoperitoneum class).

## Training and evaluation

Manifests are CSV files with columns `path` (preprocessed 512×512 PNG), `label`, `split` (train/val) and `patient_id`.

```bash
python scripts/check_split_leakage.py manifests/stage2_erect.csv          # patient-level split sanity check
python scripts/train_from_manifest.py --manifest manifests/stage2_erect.csv --tag erect
python scripts/evaluate_from_manifest.py --ckpt weights/resnet50_erect_v4.pth --manifest manifests/stage2_erect.csv --split val
python scripts/compute_paper_stats.py --csv runs/.../predictions.csv --classes free_air,normal,obstruction \
    --probs prob_free_air,prob_normal,prob_obstruction --out stats_erect
```

Recipe (see `configs/`): ImageNet-1k (V2) pretrained ResNet-50, final layer Dropout(0.4)+Linear, 512 px input,
augmentation = horizontal flip, rotation ±10°, brightness/contrast jitter 0.15, translation 5 %;
AdamW lr 1e-4, weight decay 1e-4, cosine annealing, class-balanced cross-entropy, mixed precision, batch 16;
60 epochs (position classifier 40) with early stopping; checkpoint = best validation macro-F1.
`compute_paper_stats.py` produces Wilson 95 % CIs for proportions and stratified-bootstrap (2,000 resamples, seed 42) CIs for AUROC.

Internal validation results of the released checkpoints are in `results/` (classification reports and training curves).
Temporal validation results on the 2023 test sets are reported in the paper.

## Data

The radiographs and reports are hospital data and are not publicly available because of institutional and privacy
restrictions. The manifests used for training therefore are not included; the manifest format is documented above.

## Licence

Code: MIT (see `LICENSE`). Weights: CC BY-NC 4.0 (see `WEIGHTS_LICENSE.md`). Research use only; this software is not a
medical device and has not been approved for clinical use.

## Citation

See `CITATION.cff`. The paper citation will be added on publication.
