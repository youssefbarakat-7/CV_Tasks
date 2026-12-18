"""CLI entry point for Project #04: Egyptian Currency Coin Counter & Sorter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from coin_counter import CountResult, analyze_image, render_debug_panel

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Count and classify Egyptian coins (1 EGP, 50 PT, 25 PT) from overhead photos."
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
        help="Directory for annotated outputs (default: ./outputs).",
    )
    parser.add_argument(
        "--ref-mode",
        choices=["rect", "coin", "manual"],
        default="rect",
        help="Scale calibration mode (default: rect).",
    )
    parser.add_argument(
        "--ref-width-mm",
        type=float,
        default=None,
        help="Known reference dimension in mm (default: 50.0 for rect, 25.0 for coin).",
    )
    parser.add_argument(
        "--pixels-per-mm",
        type=float,
        default=None,
        help="Known image scale in px/mm (required when --ref-mode manual).",
    )
    parser.add_argument(
        "--no-color-check",
        action="store_true",
        help="Disable HSV inner/outer ring color check and classify by diameter only.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also save a 2x2 *_pipeline.png stage visualization.",
    )
    parser.add_argument(
        "--param1",
        type=float,
        default=100.0,
        help="HoughCircles upper Canny threshold (default: 100.0).",
    )
    parser.add_argument(
        "--param2",
        type=float,
        default=32.0,
        help="HoughCircles center accumulator threshold (default: 32.0).",
    )
    parser.add_argument(
        "--save-json",
        nargs="?",
        const="AUTO",
        default=None,
        help="Save JSON results (optionally provide output JSON file path).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display each annotated result in an OpenCV window.",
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


def print_result_summary(
    result: CountResult,
    result_path: Path,
    pipeline_path: Path | None,
) -> None:
    mode_label = "Size + Color" if result.use_color_check else "Size Only"
    print("=" * 72)
    print(f"Image      : {result.image_path.name}")
    print(
        f"Calibration: mode={result.ref_mode}, scale={result.pixels_per_mm:.2f} px/mm, classifier={mode_label}"
    )
    print(
        f"Counts     : 1 EGP={result.counts.get('1 EGP', 0)} | "
        f"50 PT={result.counts.get('50 PT', 0)} | "
        f"25 PT={result.counts.get('25 PT', 0)} | "
        f"Unknown={result.counts.get('Unknown', 0)}"
    )
    print(f"Total Value: {result.total_egp:.2f} EGP ({len(result.coins)} coins)")
    print("-" * 72)
    print(
        f"{'#':>2}  {'Label':<8}  {'Dia(mm)':>8}  {'Radius(px)':>10}  "
        f"{'Color':<11}  {'S_in/S_out':>11}"
    )
    for idx, coin in enumerate(result.coins, start=1):
        sat_pair = f"{coin.s_inner:4.0f}/{coin.s_outer:<4.0f}"
        print(
            f"{idx:>2}  {coin.label:<8}  {coin.diameter_mm:>8.2f}  {coin.radius_px:>10d}  "
            f"{coin.color_class:<11}  {sat_pair:>11}"
        )
    print("-" * 72)
    print(f"Saved      : {result_path}")
    if pipeline_path is not None:
        print(f"Pipeline   : {pipeline_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.ref_mode == "manual" and (
        args.pixels_per_mm is None or args.pixels_per_mm <= 0
    ):
        print(
            "Error: --pixels-per-mm (positive float) is required when --ref-mode manual.",
            file=sys.stderr,
        )
        return 2

    try:
        image_paths = collect_images(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_dicts: list[dict] = []

    for img_path in image_paths:
        try:
            result = analyze_image(
                image_path=img_path,
                ref_mode=args.ref_mode,
                ref_width_mm=args.ref_width_mm,
                pixels_per_mm=args.pixels_per_mm,
                use_color_check=not args.no_color_check,
                param1=args.param1,
                param2=args.param2,
            )
        except Exception as exc:
            print(f"Error processing {img_path.name}: {exc}", file=sys.stderr)
            return 1

        annotated = result.debug_stages["annotated"]
        out_img_path = args.output_dir / f"{img_path.stem}_result.png"
        cv2.imwrite(str(out_img_path), annotated)

        pipeline_path: Path | None = None
        if args.debug:
            pipeline_img = render_debug_panel(result)
            pipeline_path = args.output_dir / f"{img_path.stem}_pipeline.png"
            cv2.imwrite(str(pipeline_path), pipeline_img)

        print_result_summary(result, out_img_path, pipeline_path)
        all_dicts.append(result.to_dict())

        if args.show:
            cv2.imshow(f"Coin Counter - {img_path.name}", annotated)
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
