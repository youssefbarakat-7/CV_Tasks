"""CLI entry point for Project #01: Automatic Document & ID Scanner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from scanner import ScanResult, export_pdf, render_debug_panel, scan_image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Automatically detect, perspective-rectify, and enhance angled document or ID photos."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to an image file or a directory of images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "outputs",
        help="Directory for scanned outputs (default: ./outputs).",
    )
    parser.add_argument(
        "--mode",
        choices=["bw", "gray", "color"],
        default="bw",
        help="Output enhancement mode (default: bw).",
    )
    parser.add_argument(
        "--method",
        choices=["auto", "contour", "hough"],
        default="auto",
        help="Corner detection method (default: auto).",
    )
    parser.add_argument(
        "--aspect-ratio",
        choices=["auto", "a4", "id"],
        default="auto",
        help="Target rectified aspect ratio (default: auto).",
    )
    parser.add_argument(
        "--trim-px",
        type=int,
        default=2,
        help="Pixels to trim from each rectified edge (default: 2).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also save a 2x2 *_pipeline.png stage visualization.",
    )
    parser.add_argument(
        "--pdf",
        nargs="?",
        const="AUTO",
        default=None,
        help="Export all rectified scans to a multi-page PDF (optionally specify output path).",
    )
    parser.add_argument(
        "--save-json",
        nargs="?",
        const="AUTO",
        default=None,
        help="Save scan corner coordinates and metadata to JSON.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display each rectified scan in an OpenCV window.",
    )
    return parser.parse_args(argv)


def collect_images(input_path: Path) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [input_path]

    images = sorted(
        p
        for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No supported images found in directory: {input_path}")
    return images


def print_scan_summary(
    result: ScanResult, scan_path: Path, pipeline_path: Path | None
) -> None:
    corners_str = ", ".join(f"({x:.1f}, {y:.1f})" for x, y in result.corners)
    print("=" * 72)
    print(f"Image    : {result.image_path.name}")
    print(
        f"Detected : method={result.detection_method}, mode={result.scan_mode}, "
        f"output={result.output_size[0]}x{result.output_size[1]} px"
    )
    print(f"Corners  : [{corners_str}]")
    print(f"Saved    : {scan_path}")
    if pipeline_path is not None:
        print(f"Pipeline : {pipeline_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        image_paths = collect_images(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scanned_pages: list = []
    all_dicts: list[dict] = []

    for img_path in image_paths:
        try:
            result = scan_image(
                image_path=img_path,
                mode=args.mode,
                method=args.method,
                aspect_ratio=args.aspect_ratio,
                trim_px=args.trim_px,
            )
        except Exception as exc:
            print(f"Error scanning {img_path.name}: {exc}", file=sys.stderr)
            return 1

        scan_img = result.debug_stages["scan"]
        out_scan_path = args.output_dir / f"{img_path.stem}_scan.png"
        cv2.imwrite(str(out_scan_path), scan_img)
        scanned_pages.append(scan_img)

        pipeline_path: Path | None = None
        if args.debug:
            pipeline_img = render_debug_panel(result)
            pipeline_path = args.output_dir / f"{img_path.stem}_pipeline.png"
            cv2.imwrite(str(pipeline_path), pipeline_img)

        print_scan_summary(result, out_scan_path, pipeline_path)
        all_dicts.append(result.to_dict())

        if args.show:
            cv2.imshow(f"Document Scanner - {img_path.name}", scan_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    if args.pdf is not None:
        pdf_path = (
            args.output_dir / "scanned_document.pdf"
            if args.pdf == "AUTO"
            else Path(args.pdf)
        )
        export_pdf(scanned_pages, pdf_path)
        print("-" * 72)
        print(f"PDF saved: {pdf_path} ({len(scanned_pages)} page(s))")

    if args.save_json is not None:
        json_path = (
            args.output_dir / "results.json"
            if args.save_json == "AUTO"
            else Path(args.save_json)
        )
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = all_dicts[0] if len(all_dicts) == 1 else {"results": all_dicts}
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"JSON saved: {json_path}")

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
