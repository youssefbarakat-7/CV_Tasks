"""CLI entry point for Project #11: Build-Your-Own-ISP Demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from isp import (
    BAYER_PATTERNS,
    ISPConfig,
    ISPResult,
    render_stage_grid,
    render_vs_jpeg,
    run_isp,
)

INPUT_EXTENSIONS = {".pgm", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".npy"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run the 4-stage mini-ISP (Black-Level -> Demosaic -> White Balance -> Gamma)."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a RAW/Bayer/JPEG file or a directory of images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "outputs",
        help="Directory for ISP outputs (default: ./outputs).",
    )
    parser.add_argument(
        "--bayer",
        choices=BAYER_PATTERNS,
        default=None,
        help="Override Bayer CFA pattern (default: from .meta.json or RGGB).",
    )
    parser.add_argument(
        "--bit-depth",
        type=int,
        default=None,
        help="Override sensor bit depth (e.g., 10, 12, 16).",
    )
    parser.add_argument(
        "--black-level",
        type=float,
        default=None,
        help="Override black level offset (use -1 for 0.2th-percentile auto-estimation).",
    )
    parser.add_argument(
        "--demosaic",
        choices=["opencv_ea", "bilinear"],
        default="opencv_ea",
        help="Demosaicing algorithm (default: opencv_ea).",
    )
    parser.add_argument(
        "--wb",
        choices=["gray_world", "white_patch", "manual"],
        default="gray_world",
        help="White balance method (default: gray_world).",
    )
    parser.add_argument(
        "--wb-gains",
        type=float,
        nargs=3,
        metavar=("R", "G", "B"),
        default=(1.6, 1.0, 1.3),
        help="Manual RGB gains when --wb manual (default: 1.6 1.0 1.3).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=2.2,
        help="Display gamma exponent (default: 2.2).",
    )
    parser.add_argument(
        "--exposure-ev",
        type=float,
        default=0.0,
        help="Exposure compensation in EV stops (default: 0.0).",
    )
    parser.add_argument(
        "--ref-jpeg",
        type=Path,
        default=None,
        help="Optional reference camera JPEG for side-by-side comparison.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save *_stages.png (2x2 pipeline) and *_vs_jpeg.png (when reference exists).",
    )
    parser.add_argument(
        "--save-json",
        nargs="?",
        const="AUTO",
        default=None,
        help="Save structured ISP metrics JSON.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display each final sRGB result in an OpenCV window.",
    )
    return parser.parse_args(argv)


def collect_inputs(input_path: Path) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in INPUT_EXTENSIONS:
            raise ValueError(f"Unsupported input extension: {input_path.suffix}")
        return [input_path]

    files = sorted(
        p
        for p in input_path.iterdir()
        if p.is_file()
        and p.suffix.lower() in INPUT_EXTENSIONS
        and not p.stem.endswith("_ref")
    )
    if not files:
        raise ValueError(f"No supported RAW/image files found in {input_path}")
    return files


def print_summary(
    result: ISPResult,
    srgb_path: Path,
    stages_path: Path | None,
    vs_path: Path | None,
) -> None:
    src_kind = "Simulated 12-bit Bayer" if result.is_simulated_bayer else f"RAW ({result.bit_depth}-bit)"
    wb_str = f"({result.wb_gains[0]:.2f}, {result.wb_gains[1]:.2f}, {result.wb_gains[2]:.2f})"
    print("=" * 72)
    print(f"Input      : {result.input_path.name}  [{src_kind}, {result.bayer_pattern}]")
    print(
        f"ISP Config : demosaic={result.demosaic_method}, wb={result.wb_mode} {wb_str}, "
        f"BL={result.black_level:.1f}, gamma={result.gamma:.2f}"
    )
    if result.psnr_db is not None and result.rmse is not None:
        print(f"vs. JPEG   : PSNR={result.psnr_db:.2f} dB, RMSE={result.rmse:.2f}")
    print(f"Saved      : {srgb_path}")
    if stages_path is not None:
        print(f"Stages     : {stages_path}")
    if vs_path is not None:
        print(f"Comparison : {vs_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        input_files = collect_inputs(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_dicts: list[dict] = []

    for fpath in input_files:
        cfg = ISPConfig(
            bayer_pattern=args.bayer or "RGGB",
            bit_depth=args.bit_depth,
            black_level=args.black_level,
            demosaic_method=args.demosaic,
            wb_mode=args.wb,
            wb_gains=tuple(float(v) for v in args.wb_gains),
            exposure_ev=args.exposure_ev,
            gamma=args.gamma,
        )
        # Only pass config pattern override if user explicitly set --bayer
        try:
            result = run_isp(
                input_path=fpath,
                config=cfg if args.bayer is not None else ISPConfig(
                    bayer_pattern="",  # allow .meta.json when --bayer not explicitly passed
                    bit_depth=args.bit_depth,
                    black_level=args.black_level,
                    demosaic_method=args.demosaic,
                    wb_mode=args.wb,
                    wb_gains=tuple(float(v) for v in args.wb_gains),
                    exposure_ev=args.exposure_ev,
                    gamma=args.gamma,
                ),
                ref_jpeg_path=args.ref_jpeg,
            )
        except Exception as exc:
            print(f"Error processing {fpath.name}: {exc}", file=sys.stderr)
            return 1

        srgb_path = args.output_dir / f"{fpath.stem}_srgb.png"
        cv2.imwrite(str(srgb_path), result.stage_gamma_bgr)

        stages_path: Path | None = None
        vs_path: Path | None = None
        if args.debug:
            stages_img = render_stage_grid(result)
            stages_path = args.output_dir / f"{fpath.stem}_stages.png"
            cv2.imwrite(str(stages_path), stages_img)

            if result.reference_bgr is not None:
                vs_img = render_vs_jpeg(result, result.reference_bgr)
                vs_path = args.output_dir / f"{fpath.stem}_vs_jpeg.png"
                cv2.imwrite(str(vs_path), vs_img)

        print_summary(result, srgb_path, stages_path, vs_path)
        all_dicts.append(result.to_dict())

        if args.show:
            cv2.imshow(f"Mini-ISP - {fpath.name}", result.stage_gamma_bgr)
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
