# 18 — Medical Imaging Screening Classifier

Tier 3 transfer-learning Chest X-Ray screening pipeline (`NORMAL` vs. `ABNORMAL`, stratified by Pneumonia subtype) trained and evaluated on **1,200 real clinical Chest X-Rays** from the Kermany et al. dataset (`900` train / `300` held-out test across `NORMAL`, `BACTERIAL_PNEUMONIA`, and `VIRAL_PNEUMONIA`).

## Architecture & Pipeline

1. **Frozen Pretrained CNN Backbone** — `torchvision.models.resnet18(weights=DEFAULT)` locked in `eval()` mode (`requires_grad=False`) extracts `512`-dim radiographic embeddings (`224×224` ImageNet-normalized inputs, horizontal-flip augmented on train split).
2. **Standardized Dual-Head Classifier (`ScreeningHead`)** — Standardizes features (`(x - mean) / std`, stored in the checkpoint) and passes them through `Dropout(0.25) -> Linear(512, 128) -> ReLU -> Dropout(0.20)` feeding:
   - **Binary Screening Head (`NORMAL` vs. `ABNORMAL`)** trained with inverse-frequency `BCEWithLogitsLoss(pos_weight=N_normal / N_abnormal)` to compensate for the `2:1` Abnormal:Normal clinical class imbalance.
   - **Auxiliary 3-Class Subtype Head (`NORMAL`, `BACTERIAL_PNEUMONIA`, `VIRAL_PNEUMONIA`)** trained jointly with balanced subtype weights for severity/etiology stratification.
3. **Clinical Evaluation & Stratification** — Reports binary accuracy, precision, recall (sensitivity), specificity, F1, ROC-AUC, PR-AUC, 2×2 confusion matrix, plus subtype-stratified screening metrics and a 3-class confusion matrix.
4. **Occlusion-Map Interpretability** — Slides a `40×40` neutral occluding patch (`stride=16`) in batched inference and computes signed raw-logit sensitivity drops (`COLORMAP_JET` overlay) to highlight where radiographic evidence resides.

## Quick Start

```bash
# 1. Train & evaluate on 1,200 real clinical Chest X-Rays (900 train / 300 held-out test)
python main.py train --data-dir real_photos --output-dir outputs/real --model-out models/real_model.pt

# 2. Run saved-checkpoint inference + occlusion map on any single radiograph (no retraining)
python main.py predict real_photos/test/bacterial_pneumonia_001.jpg --model models/real_model.pt --output-dir outputs/real
```

## Verified Results

### Held-Out Clinical Chest X-Ray Set (`real_photos/test/`, 300 images)
| Metric | Value |
| :--- | :---: |
| **ROC-AUC / PR-AUC** | `0.938` / `0.956` |
| **Accuracy / F1** | `84.0%` / `0.891` |
| **Sensitivity (Recall) / Precision** | `0.985` (`197/200`) / `0.814` |
| **Specificity (`NORMAL`)** | `55.0%` (`55/100`) |
| **3-Class Subtype Accuracy / Macro-F1** | `77.0%` / `0.767` |

**Stratified by Subtype (`300` Test Radiographs):**
- `NORMAL` (`100` scans): `55.0%` screening specificity (`55/100`), 3-class accuracy `60.0%` (`60/100`).
- `BACTERIAL_PNEUMONIA` (`100` scans): `97.0%` screening sensitivity (`97/100`), subtype accuracy `88.0%` (`88/100`).
- `VIRAL_PNEUMONIA` (`100` scans): `100.0%` screening sensitivity (`100/100`), subtype accuracy `83.0%` (`83/100`).

## Directory Structure

- `screening_model.py` — Frozen ResNet-18 feature extractor, `ScreeningHead`, metrics/stratification, occlusion maps, and figure renderers.
- `main.py` — CLI (`train` and `predict` subcommands).
- `real_photos/` — Stratified `1,200`-image clinical subset from `opencampus/chest-xray-pneumonia-3class-balanced` (`900` train, `300` held-out test, `manifest.csv`, `sources.json`).
- `models/` — Saved checkpoint `real_model.pt`.
- `outputs/real/` — `evaluation_dashboard.png`, `occlusion_gallery.png`, and `results.json`.
