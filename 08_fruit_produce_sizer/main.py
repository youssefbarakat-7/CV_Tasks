"""
CLI Runner for Photogrammetric Fruit & Produce Sizer (Project #08)
==================================================================

Modes:
  1. Camera Calibration:
       python main.py --calibrate calibration --board 9x6 --square-mm 25 --save-calib calibration/camera_calibration.json
  2. Produce Measurement & Grading:
       python main.py samples --calib samples/synthetic_calibration.json --output-dir outputs/samples --debug --save-json
       python main.py real_photos --output-dir outputs/real --debug --save-json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from produce_sizer import (
    CameraCalibration,
    ImageMeasurementResult,
    ProduceSizer,
    calibrate_camera_from_folder,
    render_grading_summary,
    render_pipeline_grid,
    render_result_image,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Photogrammetric Fruit & Produce Sizer & Ripeness Grader CLI."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=str,
        default=None,
        help="Input produce image or directory of images.",
    )
    parser.add_argument(
        "--calibrate",
        type=str,
        default=None,
        help="Directory of checkerboard images for one-time camera calibration.",
    )
    parser.add_argument(
        "--board",
        type=str,
        default="9x6",
        help="Checkerboard inner-corner grid COLS x ROWS (default: 9x6 for calibration, 4x3 for card).",
    )
    parser.add_argument(
        "--card-board",
        type=str,
        default="4x3",
        help="In-plane calibration card inner-corner grid COLS x ROWS (default: 4x3).",
    )
    parser.add_argument(
        "--square-mm",
        type=float,
        default=10.0,
        help="Square size in mm (25.0 recommended for --calibrate, 10.0 for in-plane card).",
    )
    parser.add_argument(
        "--save-calib",
        type=str,
        default="calibration/camera_calibration.json",
        help="Path to write camera calibration JSON when --calibrate is used.",
    )
    parser.add_argument(
        "--calib",
        type=str,
        default=None,
        help="Optional camera calibration JSON for lens undistortion.",
    )
    parser.add_argument(
        "--ref-mode",
        choices=["auto", "checkerboard", "ruler", "manual"],
        default="auto",
        help="Reference scale strategy (default: auto).",
    )
    parser.add_argument(
        "--px-per-mm",
        type=float,
        default=None,
        help="Manual scale in pixels/mm when --ref-mode manual is selected.",
    )
    parser.add_argument(
        "--seg-method",
        choices=["grabcut", "otsu"],
        default="grabcut",
        help="Produce segmentation method (default: grabcut).",
    )
    parser.add_argument(
        "--produce",
        choices=["auto", "tomato", "date"],
        default="auto",
        help="Produce type for ripeness/size grading (default: auto).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for annotated images, debug grids, and JSON.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save 2x2 diagnostic pipeline grids (*_pipeline.png).",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Save structured per-item metric & ripeness results to results.json.",
    )
    return parser.parse_args()


def _parse_board(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid board format '{spec}'; expected COLSxROWS.")
    return int(parts[0]), int(parts[1])


def main() -> None:
    args = parse_args()

    # Mode 1: Camera calibration utility
    if args.calibrate:
        board = _parse_board(args.board)
        cal_sq = 25.0 if args.square_mm == 10.0 and args.board == "9x6" else args.square_mm
        calib = calibrate_camera_from_folder(
            Path(args.calibrate), board_size=board, square_mm=cal_sq
        )
        save_p = Path(args.save_calib)
        calib.save(save_p)
        print(
            f"Calibrated {calib.image_size[0]}x{calib.image_size[1]} camera "
            f"(fx={calib.K[0,0]:.1f}, fy={calib.K[1,1]:.1f}, k1={calib.dist[0,0]:.4f}) | "
            f"reprojection RMSE = {calib.reprojection_error_px:.4f} px"
        )
        print(f"Saved calibration to {save_p}")
        if args.input is None:
            return

    if args.input is None:
        raise RuntimeError("Please pass an input image/directory or --calibrate <dir>.")

    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not in_path.exists():
        raise FileNotFoundError(f"Input path not found: {in_path}")

    calib = CameraCalibration.load(Path(args.calib)) if args.calib else None
    sizer = ProduceSizer(
        calibration=calib,
        ref_mode=args.ref_mode,
        card_board=_parse_board(args.card_board),
        card_square_mm=args.square_mm,
        manual_px_per_mm=args.px_per_mm,
        seg_method=args.seg_method,
        produce_type=args.produce,
    )

    if in_path.is_dir():
        inputs = sorted(
            p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    else:
        inputs = [in_path]

    if not inputs:
        raise RuntimeError(f"No image files found in {in_path}")

    results: list[ImageMeasurementResult] = []
    for img_path in inputs:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        res, dbg = sizer.measure_image(bgr, filename=img_path.name, return_debug=True)
        assert dbg is not None
        results.append(res)

        vis = render_result_image(dbg["rect_bgr"], res)
        cv2.imwrite(str(out_dir / f"{img_path.stem}_result.png"), vis)
        if args.debug:
            grid = render_pipeline_grid(res, dbg)
            cv2.imwrite(str(out_dir / f"{img_path.stem}_pipeline.png"), grid)

        mean_l = float(np.mean([it.length_mm for it in res.items])) if res.items else 0.0
        mean_w = float(np.mean([it.width_mm for it in res.items])) if res.items else 0.0
        print(
            f"[{res.produce_type.upper():6s}] {res.filename:32s} | "
            f"ref={res.reference.method:12s} ({res.reference.px_per_mm:.2f} px/mm) | "
            f"count={len(res.items):2d} | mean={mean_l:.1f}x{mean_w:.1f}mm"
        )

    if len(results) > 1:
        summary_img = render_grading_summary(results)
        cv2.imwrite(str(out_dir / "grading_summary.png"), summary_img)

    if args.save_json:
        payload: dict[str, Any] = {
            "config": {
                "ref_mode": args.ref_mode,
                "seg_method": args.seg_method,
                "produce_type": args.produce,
                "used_calibration": args.calib is not None,
            },
            "images": [r.to_dict() for r in results],
        }
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON results to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
