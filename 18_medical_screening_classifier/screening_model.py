"""
Transfer-Learned Medical Imaging Screening Classifier (Project #18)
===================================================================

Tier 3 pipeline:
  - Frozen pretrained CNN backbone: ResNet-18 (ImageNet weights), eval-locked.
  - Newly trained classification head:
      * Primary binary screening head (NORMAL vs ABNORMAL) trained with
        inverse-frequency pos_weight to address clinical class imbalance.
      * Auxiliary 3-class subtype head (NORMAL / BACTERIAL_PNEUMONIA /
        VIRAL_PNEUMONIA) enabling severity/subtype-stratified evaluation.
  - Clinical evaluation: binary confusion matrix, Precision, Recall
    (Sensitivity), Specificity, F1, ROC-AUC, PR-AUC, plus subtype-stratified
    breakdown and 3-class subtype confusion matrix.
  - Interpretability: batched sliding-patch occlusion sensitivity maps showing
    exactly which radiographic regions drive Abnormal predictions.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

SUBTYPES = ["NORMAL", "BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA"]
SUBTYPE_TO_IDX = {name: idx for idx, name in enumerate(SUBTYPES)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class SampleRecord:
    """Single labeled image record loaded from manifest.csv."""

    path: Path
    rel_name: str
    split: str
    binary_label: int  # 0 = NORMAL, 1 = ABNORMAL
    subtype: str
    subtype_idx: int


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_manifest(data_dir: Path) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Load train and test SampleRecords from <data_dir>/manifest.csv."""
    manifest_path = data_dir / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Expected manifest.csv in {data_dir}")

    train_recs: list[SampleRecord] = []
    test_recs: list[SampleRecord] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            subtype = row["subtype"].strip().upper()
            if subtype not in SUBTYPE_TO_IDX:
                raise ValueError(f"Unknown subtype '{subtype}' in {manifest_path}")
            b_str = row["binary_label"].strip().upper()
            binary = 0 if b_str == "NORMAL" else 1
            rec = SampleRecord(
                path=data_dir / row["filename"],
                rel_name=row["filename"],
                split=row["split"].strip().lower(),
                binary_label=binary,
                subtype=subtype,
                subtype_idx=SUBTYPE_TO_IDX[subtype],
            )
            if rec.split == "train":
                train_recs.append(rec)
            elif rec.split in ("test", "val", "validation"):
                test_recs.append(rec)

    if not train_recs or not test_recs:
        raise RuntimeError(f"Need non-empty train and test splits in {manifest_path}")
    return train_recs, test_recs


def _build_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_frozen_resnet18() -> nn.Module:
    """Load ResNet-18 ImageNet backbone with classification FC replaced by Identity."""
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()
    return backbone


class ScreeningHead(nn.Module):
    """Lightweight transfer-learned screening + subtype classification head."""

    def __init__(self, in_dim: int = 512, hidden_dim: int = 128, num_subtypes: int = 3) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
        )
        self.binary_head = nn.Linear(hidden_dim, 1)
        self.subtype_head = nn.Linear(hidden_dim, num_subtypes)

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(feats)
        return self.binary_head(h).squeeze(-1), self.subtype_head(h)


def extract_features(
    backbone: nn.Module,
    records: list[SampleRecord],
    augment_hflip: bool = False,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract 512-dim frozen ResNet18 features once per image on CPU."""
    tfm = _build_eval_transform()
    imgs: list[torch.Tensor] = []
    bin_y: list[int] = []
    sub_y: list[int] = []

    for rec in records:
        pil_im = Image.open(rec.path).convert("RGB")
        t = tfm(pil_im)
        imgs.append(t)
        bin_y.append(rec.binary_label)
        sub_y.append(rec.subtype_idx)
        if augment_hflip:
            imgs.append(torch.flip(t, dims=[2]))
            bin_y.append(rec.binary_label)
            sub_y.append(rec.subtype_idx)

    x_tensor = torch.stack(imgs, dim=0)
    feats_list: list[torch.Tensor] = []
    backbone.eval()
    with torch.no_grad():
        for start in range(0, len(x_tensor), batch_size):
            batch = x_tensor[start : start + batch_size]
            feats_list.append(backbone(batch))

    return (
        torch.cat(feats_list, dim=0),
        torch.tensor(bin_y, dtype=torch.float32),
        torch.tensor(sub_y, dtype=torch.long),
    )


def train_screening_model(
    data_dir: Path,
    model_out: Path,
    epochs: int = 25,
    lr: float = 8e-4,
    threshold: float = 0.5,
    seed: int = 42,
) -> tuple[dict[str, Any], list[SampleRecord], np.ndarray, np.ndarray]:
    """
    Freeze ResNet-18 backbone, extract standardized 512-dim features, train
    ScreeningHead with class-imbalance pos_weight + balanced subtype loss,
    evaluate on held-out test split, and save checkpoint .pt.
    """
    set_seed(seed)
    train_recs, test_recs = load_manifest(data_dir)
    backbone = build_frozen_resnet18()

    train_x, train_bin, train_sub = extract_features(
        backbone, train_recs, augment_hflip=True
    )
    test_x, test_bin, test_sub = extract_features(
        backbone, test_recs, augment_hflip=False
    )

    feat_mean = train_x.mean(dim=0, keepdim=True)
    feat_std = train_x.std(dim=0, keepdim=True) + 1e-5
    train_z = (train_x - feat_mean) / feat_std
    test_z = (test_x - feat_mean) / feat_std

    n_pos = max(1, int(torch.sum(train_bin == 1).item()))
    n_neg = max(1, int(torch.sum(train_bin == 0).item()))
    pos_weight = torch.tensor([n_neg / float(n_pos)], dtype=torch.float32)

    sub_counts = torch.tensor(
        [max(1, int(torch.sum(train_sub == i).item())) for i in range(len(SUBTYPES))],
        dtype=torch.float32,
    )
    # Give binary-paired Abnormal subtypes balanced collective weight vs NORMAL
    sub_weights = torch.tensor(
        [1.0 / sub_counts[0], 0.5 / sub_counts[1], 0.5 / sub_counts[2]],
        dtype=torch.float32,
    )
    sub_weights = sub_weights / sub_weights.mean()

    head = ScreeningHead(in_dim=train_x.shape[1], hidden_dim=128, num_subtypes=len(SUBTYPES))
    criterion_bin = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    criterion_sub = nn.CrossEntropyLoss(weight=sub_weights)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.25)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ds = TensorDataset(train_z, train_bin, train_sub)
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    history: list[dict[str, float]] = []
    for ep in range(1, epochs + 1):
        head.train()
        tot_loss = 0.0
        for bx, by_bin, by_sub in loader:
            optimizer.zero_grad()
            logit_bin, logit_sub = head(bx)
            loss = criterion_bin(logit_bin, by_bin) + 0.35 * criterion_sub(logit_sub, by_sub)
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item()) * len(bx)
        scheduler.step()
        if ep in (1, 5, 10, 15, epochs):
            history.append({"epoch": ep, "loss": round(tot_loss / len(ds), 4)})

    # Held-out test evaluation
    head.eval()
    with torch.no_grad():
        test_logits_bin, test_logits_sub = head(test_z)
        probs_abn = torch.sigmoid(test_logits_bin).numpy()
        probs_sub = torch.softmax(test_logits_sub, dim=1).numpy()

    metrics = compute_clinical_metrics(
        test_recs=test_recs,
        probs_abnormal=probs_abn,
        probs_subtype=probs_sub,
        threshold=threshold,
    )
    metrics["train_summary"] = {
        "train_images": len(train_recs),
        "test_images": len(test_recs),
        "train_normal": n_neg // 2,
        "train_abnormal": n_pos // 2,
        "imbalance_ratio_abn_to_norm": round((n_pos / float(n_neg)), 2),
        "bce_pos_weight": round(float(pos_weight.item()), 4),
        "epochs": epochs,
        "loss_trace": history,
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": "resnet18",
            "subtypes": SUBTYPES,
            "threshold": float(threshold),
            "pos_weight": float(pos_weight.item()),
            "feat_mean": feat_mean.squeeze(0),
            "feat_std": feat_std.squeeze(0),
            "head_state_dict": head.state_dict(),
            "train_summary": metrics["train_summary"],
        },
        model_out,
    )
    return metrics, test_recs, probs_abn, probs_sub


def compute_clinical_metrics(
    test_recs: list[SampleRecord],
    probs_abnormal: np.ndarray,
    probs_subtype: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary screening metrics, ROC/PR curves, and subtype-stratified stats."""
    y_true = np.array([r.binary_label for r in test_recs], dtype=np.int64)
    y_pred = (probs_abnormal >= threshold).astype(np.int64)
    sub_true = np.array([r.subtype_idx for r in test_recs], dtype=np.int64)
    sub_pred = np.argmax(probs_subtype, axis=1)

    cm_bin = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm_bin.ravel()]

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    specificity = float(tn / max(1, tn + fp))
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, probs_abnormal))
    pr_auc = float(average_precision_score(y_true, probs_abnormal))

    # Subtype-stratified evaluation (Stretch goal)
    stratified: dict[str, Any] = {}
    for s_idx, s_name in enumerate(SUBTYPES):
        mask = sub_true == s_idx
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        expected_bin = 0 if s_name == "NORMAL" else 1
        bin_acc_s = float(np.mean(y_pred[mask] == expected_bin))
        sub_acc_s = float(np.mean(sub_pred[mask] == s_idx))
        stratified[s_name] = {
            "count": cnt,
            "expected_binary": "NORMAL" if expected_bin == 0 else "ABNORMAL",
            "binary_correct": int(np.sum(y_pred[mask] == expected_bin)),
            "binary_accuracy": round(bin_acc_s, 4),
            "metric_label": "Specificity" if expected_bin == 0 else "Sensitivity (Recall)",
            "mean_p_abnormal": round(float(np.mean(probs_abnormal[mask])), 4),
            "subtype_accuracy": round(sub_acc_s, 4),
        }

    cm_sub = confusion_matrix(sub_true, sub_pred, labels=list(range(len(SUBTYPES))))
    sub_macro_f1 = float(f1_score(sub_true, sub_pred, average="macro", zero_division=0))

    per_image = []
    for i, rec in enumerate(test_recs):
        per_image.append(
            {
                "filename": rec.rel_name,
                "true_binary": "NORMAL" if rec.binary_label == 0 else "ABNORMAL",
                "pred_binary": "NORMAL" if y_pred[i] == 0 else "ABNORMAL",
                "p_abnormal": round(float(probs_abnormal[i]), 4),
                "true_subtype": rec.subtype,
                "pred_subtype": SUBTYPES[int(sub_pred[i])],
                "correct_binary": bool(y_pred[i] == rec.binary_label),
            }
        )

    return {
        "binary_metrics": {
            "threshold": float(threshold),
            "accuracy": round(acc, 4),
            "precision": round(precision, 4),
            "recall_sensitivity": round(recall, 4),
            "specificity": round(specificity, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        },
        "stratified_by_subtype": stratified,
        "subtype_3class": {
            "labels": SUBTYPES,
            "accuracy": round(float(accuracy_score(sub_true, sub_pred)), 4),
            "macro_f1": round(sub_macro_f1, 4),
            "confusion_matrix": cm_sub.tolist(),
        },
        "test_predictions": per_image,
    }


def compute_occlusion_map(
    backbone: nn.Module,
    head: nn.Module,
    img_path: Path,
    feat_mean: torch.Tensor | None = None,
    feat_std: torch.Tensor | None = None,
    patch_size: int = 40,
    stride: int = 16,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Sliding gray-patch occlusion sensitivity map (Week 12 interpretability).
    Uses raw signed logit drops for the predicted class (rather than saturated
    sigmoid probabilities) so heatmaps remain vivid even on high-confidence scans.
    """
    tfm = _build_eval_transform()
    pil_im = Image.open(img_path).convert("RGB")
    rgb_224 = np.array(pil_im.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
    base_t = tfm(pil_im)  # [3, 224, 224]

    def _forward_head(feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if feat_mean is not None and feat_std is not None:
            feats = (feats - feat_mean.unsqueeze(0)) / feat_std.unsqueeze(0)
        return head(feats)

    backbone.eval()
    head.eval()
    with torch.no_grad():
        base_feat = backbone(base_t.unsqueeze(0))
        b_log, s_log = _forward_head(base_feat)
        base_logit = float(b_log[0].item())
        base_p = float(torch.sigmoid(b_log)[0].item())
        sub_p = torch.softmax(s_log, dim=1)[0].numpy()

    sign = 1.0 if base_logit >= 0.0 else -1.0
    target_base = sign * base_logit

    occluded_batches: list[torch.Tensor] = []
    coords: list[tuple[int, int]] = []
    ys = list(range(0, 224 - patch_size + 1, stride))
    xs = list(range(0, 224 - patch_size + 1, stride))
    for y in ys:
        for x in xs:
            occ = base_t.clone()
            occ[:, y : y + patch_size, x : x + patch_size] = 0.0
            occluded_batches.append(occ)
            coords.append((y, x))

    occ_logits: list[float] = []
    x_stack = torch.stack(occluded_batches, dim=0)
    with torch.no_grad():
        for start in range(0, len(x_stack), batch_size):
            feats = backbone(x_stack[start : start + batch_size])
            logits_b, _ = _forward_head(feats)
            occ_logits.extend(logits_b.tolist())

    heat = np.zeros((224, 224), dtype=np.float32)
    counts = np.zeros((224, 224), dtype=np.float32)
    for (y, x), l_occ in zip(coords, occ_logits):
        drop = max(0.0, target_base - sign * l_occ)
        heat[y : y + patch_size, x : x + patch_size] += drop
        counts[y : y + patch_size, x : x + patch_size] += 1.0

    heat = heat / np.maximum(counts, 1.0)
    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=10.0)
    max_h = float(np.max(heat))
    if max_h > 1e-6:
        heat_norm = np.clip(heat / max_h, 0.0, 1.0)
    else:
        heat_norm = np.zeros_like(heat)

    return rgb_224, heat_norm, base_p, sub_p


def load_saved_model(model_path: Path) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    """Reload frozen ResNet-18 backbone and trained ScreeningHead from checkpoint."""
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    backbone = build_frozen_resnet18()
    head = ScreeningHead(in_dim=512, hidden_dim=128, num_subtypes=len(ckpt["subtypes"]))
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()
    return backbone, head, ckpt


def render_evaluation_dashboard(
    metrics: dict[str, Any],
    test_recs: list[SampleRecord],
    probs_abn: np.ndarray,
    out_path: Path,
    title_prefix: str = "Medical Screening Classifier",
) -> None:
    """Render 2x2 evaluation figure: Binary CM, ROC/PR Curves, Subtype Sensitivity/Spec, 3-Class CM."""
    y_true = np.array([r.binary_label for r in test_recs], dtype=np.int64)
    bm = metrics["binary_metrics"]
    cm = np.array(
        [
            [bm["confusion_matrix"]["tn"], bm["confusion_matrix"]["fp"]],
            [bm["confusion_matrix"]["fn"], bm["confusion_matrix"]["tp"]],
        ]
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.8), dpi=130)
    fig.patch.set_facecolor("#181A20")
    fig.suptitle(
        f"{title_prefix}\n"
        f"Acc={bm['accuracy']:.1%}  |  Prec={bm['precision']:.3f}  |  "
        f"Recall={bm['recall_sensitivity']:.3f}  |  Spec={bm['specificity']:.3f}  |  "
        f"F1={bm['f1_score']:.3f}  |  ROC-AUC={bm['roc_auc']:.3f}",
        color="#F0F4F8",
        fontsize=11.5,
        fontweight="bold",
        y=0.975,
    )

    def _style_ax(ax: Any, sub_title: str) -> None:
        ax.set_facecolor("#20232B")
        ax.set_title(sub_title, color="#E6ECF2", fontsize=11, pad=10, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_color("#464C5C")
        ax.tick_params(colors="#C8D0DC", labelsize=9.5)

    # Panel 1: Binary Confusion Matrix
    ax1 = axes[0, 0]
    _style_ax(ax1, "1. Binary Screening Confusion Matrix")
    ax1.imshow(cm, cmap="Blues", aspect="auto")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Pred NORMAL", "Pred ABNORMAL"])
    ax1.set_yticklabels(["True NORMAL", "True ABNORMAL"])
    for r in range(2):
        for c in range(2):
            v = int(cm[r, c])
            col = "white" if v > cm.max() * 0.55 else "#10141A"
            ax1.text(c, r, f"{v}", ha="center", va="center", color=col, fontsize=16, fontweight="bold")

    # Panel 2: ROC & Precision-Recall Curves
    ax2 = axes[0, 1]
    _style_ax(ax2, f"2. ROC-AUC ({bm['roc_auc']:.3f}) & PR-AUC ({bm['pr_auc']:.3f})")
    fpr, tpr, _ = roc_curve(y_true, probs_abn)
    prec_c, rec_c, _ = precision_recall_curve(y_true, probs_abn)
    ax2.plot(fpr, tpr, color="#4FD18A", lw=2.4, label=f"ROC Curve (AUC={bm['roc_auc']:.3f})")
    ax2.plot(rec_c, prec_c, color="#58B4FF", lw=2.2, label=f"PR Curve (AP={bm['pr_auc']:.3f})")
    ax2.plot([0, 1], [0, 1], "--", color="#687080", lw=1.2)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_xlabel("FPR (ROC) / Recall (PR)", color="#C8D0DC", fontsize=9.5)
    ax2.set_ylabel("TPR (ROC) / Precision (PR)", color="#C8D0DC", fontsize=9.5)
    ax2.grid(alpha=0.2, color="#788296")
    ax2.legend(loc="lower left", facecolor="#181A20", edgecolor="#464C5C", labelcolor="#E6ECF2", fontsize=8.8)

    # Panel 3: Stratified by Subtype (Stretch Goal)
    ax3 = axes[1, 0]
    _style_ax(ax3, "3. Stratified Binary Screening by Subtype")
    strat = metrics["stratified_by_subtype"]
    s_names = list(strat.keys())
    s_vals = [strat[k]["binary_accuracy"] * 100.0 for k in s_names]
    s_labels = [
        f"{k.replace('_PNEUMONIA', '')}\n({strat[k]['metric_label'].split(' ')[0]})"
        for k in s_names
    ]
    colors_bar = ["#62C8F5" if k == "NORMAL" else "#50D28A" for k in s_names]
    bars = ax3.bar(range(len(s_names)), s_vals, color=colors_bar, width=0.52)
    ax3.set_xticks(range(len(s_names)))
    ax3.set_xticklabels(s_labels, fontsize=9)
    ax3.set_ylim(0, 115)
    ax3.set_ylabel("Screening Accuracy (%)", color="#C8D0DC", fontsize=9.5)
    ax3.grid(axis="y", alpha=0.2, color="#788296")
    for b, k in zip(bars, s_names):
        cnt = strat[k]["count"]
        cor = strat[k]["binary_correct"]
        ax3.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 2.5,
            f"{b.get_height():.1f}%\n({cor}/{cnt})",
            ha="center",
            va="bottom",
            color="#F0F4F8",
            fontsize=8.8,
        )

    # Panel 4: Auxiliary 3-Class Subtype Confusion Matrix
    ax4 = axes[1, 1]
    sub_info = metrics["subtype_3class"]
    _style_ax(
        ax4,
        f"4. Auxiliary 3-Class Subtype CM (Acc={sub_info['accuracy']:.1%}, Macro-F1={sub_info['macro_f1']:.3f})",
    )
    cm_sub = np.array(sub_info["confusion_matrix"])
    short_sub = [s.replace("_PNEUMONIA", "") for s in sub_info["labels"]]
    ax4.imshow(cm_sub, cmap="Greens", aspect="auto")
    ax4.set_xticks(range(len(short_sub)))
    ax4.set_yticks(range(len(short_sub)))
    ax4.set_xticklabels(short_sub, fontsize=9)
    ax4.set_yticklabels(short_sub, fontsize=9)
    for r in range(len(short_sub)):
        for c in range(len(short_sub)):
            v = int(cm_sub[r, c])
            col = "white" if v > cm_sub.max() * 0.55 else "#10141A"
            ax4.text(c, r, f"{v}", ha="center", va="center", color=col, fontsize=13, fontweight="bold")

    plt.tight_layout(rect=[0, 0.01, 1, 0.915])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_occlusion_gallery(
    model_path: Path,
    test_recs: list[SampleRecord],
    probs_abn: np.ndarray,
    out_path: Path,
) -> None:
    """Render 4x3 occlusion interpretability gallery across representative test cases."""
    backbone, head, ckpt = load_saved_model(model_path)
    feat_mean = ckpt.get("feat_mean")
    feat_std = ckpt.get("feat_std")

    # Pick one confident/representative case from Bacterial, Viral, Normal + hardest/misclassified
    picked: list[tuple[str, int]] = []
    for target_sub in ("BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA", "NORMAL"):
        idxs = [i for i, r in enumerate(test_recs) if r.subtype == target_sub]
        if not idxs:
            continue
        if target_sub == "NORMAL":
            best = min(idxs, key=lambda i: probs_abn[i])
        else:
            best = max(idxs, key=lambda i: probs_abn[i])
        picked.append((f"{target_sub.replace('_PNEUMONIA', '')} Example", best))

    used = {i for _, i in picked}
    rem = [i for i in range(len(test_recs)) if i not in used]
    if rem:
        # Prefer a misclassified sample if any, else closest to threshold 0.5
        wrong = [i for i in rem if (probs_abn[i] >= 0.5) != bool(test_recs[i].binary_label)]
        if wrong:
            hardest = wrong[0]
            lbl = "Borderline / Misclassified"
        else:
            hardest = min(rem, key=lambda i: abs(probs_abn[i] - 0.5))
            lbl = "Highest-Uncertainty Borderline"
        picked.append((lbl, hardest))

    n_rows = len(picked)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.5, 3.2 * n_rows), dpi=130)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.patch.set_facecolor("#181A20")
    fig.suptitle(
        "Occlusion-Map Interpretability Gallery (Where the Model Finds Pathology Evidence)",
        color="#F0F4F8",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    col_titles = ["Original Radiograph (224x224)", "Occlusion Sensitivity Map", "Heatmap Overlay + Screening Call"]
    for row_idx, (tag, rec_idx) in enumerate(picked):
        rec = test_recs[rec_idx]
        rgb, heat, base_p, sub_p = compute_occlusion_map(
            backbone, head, rec.path, feat_mean=feat_mean, feat_std=feat_std
        )
        heat_u8 = (heat * 255).astype(np.uint8)
        jet_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb, 0.58, jet_rgb, 0.42, 0)

        pred_bin = "ABNORMAL" if base_p >= 0.5 else "NORMAL"
        true_bin = "ABNORMAL" if rec.binary_label == 1 else "NORMAL"
        pred_sub = SUBTYPES[int(np.argmax(sub_p))].replace("_PNEUMONIA", "")

        imgs = [rgb, jet_rgb, overlay]
        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            ax.imshow(imgs[col_idx])
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], color="#E6ECF2", fontsize=10, fontweight="bold", pad=8)
        axes[row_idx, 0].set_title(
            f"{tag}\nTrue: {true_bin} ({rec.subtype.replace('_PNEUMONIA','')})",
            color="#DCE2EC" if row_idx > 0 else "#E6ECF2",
            fontsize=9.2,
            pad=6,
        )
        axes[row_idx, 2].set_title(
            f"Pred: {pred_bin} (P={base_p:.2f}, {pred_sub})",
            color="#50D28A" if pred_bin == true_bin else "#FF6B6B",
            fontsize=9.4,
            fontweight="bold",
            pad=6,
        )

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_single_prediction_card(
    backbone: nn.Module,
    head: nn.Module,
    img_path: Path,
    threshold: float,
    out_path: Path,
    feat_mean: torch.Tensor | None = None,
    feat_std: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run saved-model inference + occlusion map for a single image and save card PNG."""
    rgb, heat, base_p, sub_p = compute_occlusion_map(
        backbone, head, img_path, feat_mean=feat_mean, feat_std=feat_std
    )
    heat_u8 = (heat * 255).astype(np.uint8)
    jet_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb, 0.58, jet_rgb, 0.42, 0)

    pred_bin = "ABNORMAL" if base_p >= threshold else "NORMAL"
    pred_sub = SUBTYPES[int(np.argmax(sub_p))]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), dpi=130)
    fig.patch.set_facecolor("#181A20")
    fig.suptitle(
        f"{img_path.name} -> {pred_bin} (P={base_p:.3f} | Subtype: {pred_sub})",
        color="#50D28A" if pred_bin == "NORMAL" else "#FF9F43",
        fontsize=12,
        fontweight="bold",
    )
    for ax, im, title in zip(
        axes,
        [rgb, jet_rgb, overlay],
        ["Input Radiograph", "Occlusion Sensitivity Map", "Abnormality Evidence Overlay"],
    ):
        ax.imshow(im)
        ax.set_title(title, color="#E6ECF2", fontsize=10, pad=6)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0.02, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "filename": img_path.name,
        "pred_binary": pred_bin,
        "p_abnormal": round(float(base_p), 4),
        "pred_subtype": pred_sub,
        "subtype_probs": {SUBTYPES[i]: round(float(sub_p[i]), 4) for i in range(len(SUBTYPES))},
    }
