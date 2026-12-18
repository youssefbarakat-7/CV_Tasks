"""
CLI Runner for Medical Imaging Screening Classifier (Project #18)
==================================================================

Usage examples:
  # Train frozen-ResNet18 + head & evaluate on clinical Chest X-Rays:
  python main.py train --data-dir real_photos --output-dir outputs/real --model-out models/real_model.pt

  # Run saved-model inference + occlusion map on any single radiograph:
  python main.py predict real_photos/test/bacterial_pneumonia_001.jpg --model models/real_model.pt --output-dir outputs/real
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from screening_model import (
    load_saved_model,
    render_evaluation_dashboard,
    render_occlusion_gallery,
    render_single_prediction_card,
    train_screening_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transfer-learned Medical Imaging Screening Classifier (Project #18)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser(
        "train",
        help="Train the classification head atop frozen ResNet-18 features and evaluate on test split.",
    )
    p_train.add_argument("--data-dir", required=True, type=str, help="Dataset dir with manifest.csv.")
    p_train.add_argument("--output-dir", required=True, type=str, help="Directory for charts and results.json.")
    p_train.add_argument("--model-out", required=True, type=str, help="Output .pt checkpoint path.")
    p_train.add_argument("--epochs", type=int, default=25, help="Head training epochs (default: 25).")
    p_train.add_argument("--lr", type=float, default=8e-4, help="AdamW learning rate (default: 8e-4).")
    p_train.add_argument("--threshold", type=float, default=0.5, help="Abnormal classification threshold.")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")

    p_pred = sub.add_parser(
        "predict",
        help="Run saved-checkpoint screening inference + occlusion map on one image.",
    )
    p_pred.add_argument("image", type=str, help="Path to radiograph image.")
    p_pred.add_argument("--model", required=True, type=str, help="Trained .pt checkpoint path.")
    p_pred.add_argument("--output-dir", required=True, type=str, help="Directory for prediction card PNG.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "train":
        data_dir = Path(args.data_dir)
        out_dir = Path(args.output_dir)
        model_out = Path(args.model_out)
        out_dir.mkdir(parents=True, exist_ok=True)

        metrics, test_recs, probs_abn, _ = train_screening_model(
            data_dir=data_dir,
            model_out=model_out,
            epochs=args.epochs,
            lr=args.lr,
            threshold=args.threshold,
            seed=args.seed,
        )

        title_prefix = "Real Chest X-Ray Screening (ResNet-18 Transfer Learning)"
        render_evaluation_dashboard(
            metrics=metrics,
            test_recs=test_recs,
            probs_abn=probs_abn,
            out_path=out_dir / "evaluation_dashboard.png",
            title_prefix=title_prefix,
        )
        render_occlusion_gallery(
            model_path=model_out,
            test_recs=test_recs,
            probs_abn=probs_abn,
            out_path=out_dir / "occlusion_gallery.png",
        )
        (out_dir / "results.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )

        bm = metrics["binary_metrics"]
        print(
            f"[{data_dir.name}] Acc={bm['accuracy']:.1%} | Prec={bm['precision']:.3f} | "
            f"Recall={bm['recall_sensitivity']:.3f} | Spec={bm['specificity']:.3f} | "
            f"F1={bm['f1_score']:.3f} | ROC-AUC={bm['roc_auc']:.3f} | PR-AUC={bm['pr_auc']:.3f}"
        )
        for s_name, s_val in metrics["stratified_by_subtype"].items():
            print(
                f"  - {s_name:20s}: {s_val['metric_label']}={s_val['binary_accuracy']:.1%} "
                f"({s_val['binary_correct']}/{s_val['count']}) | SubtypeAcc={s_val['subtype_accuracy']:.1%}"
            )
        print(f"Saved checkpoint: {model_out}")
        print(f"Saved outputs to: {out_dir}")

    elif args.command == "predict":
        img_path = Path(args.image)
        model_path = Path(args.model)
        out_dir = Path(args.output_dir)
        backbone, head, ckpt = load_saved_model(model_path)
        card_path = out_dir / f"{img_path.stem}_prediction.png"
        pred = render_single_prediction_card(
            backbone=backbone,
            head=head,
            img_path=img_path,
            threshold=float(ckpt["threshold"]),
            out_path=card_path,
            feat_mean=ckpt.get("feat_mean"),
            feat_std=ckpt.get("feat_std"),
        )
        print(json.dumps(pred, indent=2))
        print(f"Saved prediction card to {card_path}")


if __name__ == "__main__":
    main()
