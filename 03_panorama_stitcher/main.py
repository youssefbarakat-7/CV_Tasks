"""CLI entry point for Project #03: Landmark & Campus Panorama Stitcher."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from stitcher import (
    IMAGE_EXTENSIONS,
    StitchConfig,
    StitchResult,
    render_pipeline_visual,
    stitch_directory,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Stitch overlapping photos into a seamless panorama using SIFT/ORB + RANSAC + multi-band blending."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a panorama image folder or parent folder of panorama sets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "outputs",
        help="Directory for stitched outputs (default: ./outputs).",
    )
    parser.add_argument(
        "--feature",
        choices=["sift", "orb"],
        default="sift",
        help="Local feature detector/descriptor (default: sift).",
    )
    parser.add_argument(
        "--blend",
        choices=["multiband", "feather"],
        default="multiband",
        help="Blending mode across seams (default: multiband).",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.75,
        help="Lowe's ratio test threshold (default: 0.75).",
    )
    parser.add_argument(
        "--ransac-thresh",
        type=float,
        default=4.0,
        help="RANSAC homography reprojection threshold in pixels (default: 4.0).",
    )
    parser.add_argument(
        "--no-auto-order",
        action="store_true",
        help="Disable automatic pairwise-order detection and stitch in filename order.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1000,
        help="Downscale input images wider than this many pixels (default: 1000).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also save *_pipeline.png showing ordered inputs, RANSAC matches, and final panorama.",
    )
    parser.add_argument(
        "--save-json",
        nargs="?",
        const="AUTO",
        default=None,
        help="Save structured stitching diagnostics JSON.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display each stitched panorama in an OpenCV window.",
    )
    return parser.parse_args(argv)


def _is_pano_dir(path: Path) -> bool:
    imgs = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return len(imgs) >= 2


def discover_sets(input_path: Path) -> list[Path]:
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_path}")
    if _is_pano_dir(input_path):
        return [input_path]

    subdirs = sorted(p for p in input_path.iterdir() if p.is_dir() and _is_pano_dir(p))
    if not subdirs:
        raise ValueError(f"No panorama folders with >=2 images found in: {input_path}")
    return subdirs


def print_summary(
    result: StitchResult, pano_path: Path, pipeline_path: Path | None
) -> None:
    print("=" * 72)
    print(
        f"Panorama   : {result.set_name} ({len(result.ordered_indices)}/{len(result.input_paths)} stitched)"
    )
    print(
        f"Config     : feature={result.feature_method}, blend={result.blend_method}, "
        f"auto_order={result.auto_order}, avg_inliers={result.avg_inliers:.1f}"
    )
    print(f"Order      : {' -> '.join(result.ordered_names)}")
    print(f"Output     : {result.output_size[0]} x {result.output_size[1]} px")
    print(f"Saved      : {pano_path}")
    if pipeline_path is not None:
        print(f"Pipeline   : {pipeline_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        pano_dirs = discover_sets(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_dicts: list[dict] = []

    for pdir in pano_dirs:
        cfg = StitchConfig(
            feature=args.feature,
            blend=args.blend,
            ratio_thresh=args.ratio,
            ransac_thresh=args.ransac_thresh,
            auto_order=not args.no_auto_order,
            max_input_width=args.max_width,
        )
        try:
            result = stitch_directory(pdir, cfg)
        except Exception as exc:
            print(f"Error stitching {pdir.name}: {exc}", file=sys.stderr)
            return 1

        pano_path = args.output_dir / f"{pdir.name}_panorama.png"
        cv2.imwrite(str(pano_path), result.panorama_bgr)

        pipeline_path: Path | None = None
        if args.debug:
            pipe_img = render_pipeline_visual(result)
            pipeline_path = args.output_dir / f"{pdir.name}_pipeline.png"
            cv2.imwrite(str(pipeline_path), pipe_img)

        print_summary(result, pano_path, pipeline_path)
        all_dicts.append(result.to_dict())

        if args.show:
            cv2.imshow(f"Panorama - {pdir.name}", result.panorama_bgr)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    if args.save_json is not None:
        json_path = (
            args.output_dir / "results.json"
            if args.save_json == "AUTO"
            else Path(args.save_json)
        )
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = all_dicts[0] if len(all_dicts) == 1 else {"results": all_dicts}
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"JSON saved : {json_path}")

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
