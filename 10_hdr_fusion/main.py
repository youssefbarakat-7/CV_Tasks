"""CLI entry point for Project #10: Multi-Exposure HDR Fusion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from hdr_fusion import (
    IMAGE_EXTENSIONS,
    HDRConfig,
    HDRResult,
    fuse_bracket,
    render_comparison_grid,
    render_ghost_comparison,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Fuse multi-exposure brackets into tone-mapped HDR images with ghost removal."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a bracket directory or parent directory of bracket folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "outputs",
        help="Directory for HDR outputs (default: ./outputs).",
    )
    parser.add_argument(
        "--tonemap",
        choices=["reinhard", "aces", "drago"],
        default="reinhard",
        help="Tone mapping operator (default: reinhard).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=2.2,
        help="Display gamma exponent (default: 2.2).",
    )
    parser.add_argument(
        "--key",
        type=float,
        default=0.18,
        help="Reinhard mid-gray key value (default: 0.18).",
    )
    parser.add_argument(
        "--saturation",
        type=float,
        default=1.12,
        help="Output saturation multiplier (default: 1.12).",
    )
    parser.add_argument(
        "--no-align",
        action="store_true",
        help="Disable MTB frame alignment before merging.",
    )
    parser.add_argument(
        "--no-deghost",
        action="store_true",
        help="Disable motion ghost detection and suppression.",
    )
    parser.add_argument(
        "--ghost-threshold",
        type=float,
        default=0.22,
        help="Per-pixel sRGB inconsistency threshold for ghost removal (default: 0.22).",
    )
    parser.add_argument(
        "--compare-deghost",
        action="store_true",
        help="Save a 3-panel *_ghost_compare.png comparing merge without vs. with ghost removal.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save *_comparison.png showing input bracket strip + Before/After HDR.",
    )
    parser.add_argument(
        "--save-json",
        nargs="?",
        const="AUTO",
        default=None,
        help="Save structured HDR bracket metrics JSON.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display each tone-mapped HDR result in an OpenCV window.",
    )
    return parser.parse_args(argv)


def _is_bracket_dir(path: Path) -> bool:
    if (path / "exposures.json").exists() or (path / "list.txt").exists():
        return True
    imgs = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return len(imgs) >= 2


def discover_brackets(input_path: Path) -> list[Path]:
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_path}")
    if _is_bracket_dir(input_path):
        return [input_path]

    subdirs = sorted(p for p in input_path.iterdir() if p.is_dir() and _is_bracket_dir(p))
    if not subdirs:
        raise ValueError(f"No exposure bracket directories found inside: {input_path}")
    return subdirs


def print_bracket_summary(
    result: HDRResult,
    hdr_path: Path,
    comp_path: Path | None,
    ghost_path: Path | None,
) -> None:
    exp_range = f"{result.exposure_times[0]:.4g}s .. {result.exposure_times[-1]:.4g}s"
    print("=" * 72)
    print(f"Bracket    : {result.bracket_name} ({len(result.frame_paths)} frames, {exp_range})")
    print(
        f"HDR Stats  : tonemap={result.tonemap_method}, DR={result.dynamic_range_ev:.2f} EV, "
        f"clipped={result.clipped_before_pct:.1f}% -> {result.clipped_after_pct:.1f}%, "
        f"ghost_masked={result.ghost_pixel_pct:.1f}%"
    )
    print(f"Saved      : {hdr_path}")
    if comp_path is not None:
        print(f"Comparison : {comp_path}")
    if ghost_path is not None:
        print(f"GhostCmp   : {ghost_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        brackets = discover_brackets(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_dicts: list[dict] = []

    for bdir in brackets:
        cfg = HDRConfig(
            tonemap=args.tonemap,
            gamma=args.gamma,
            key=args.key,
            saturation=args.saturation,
            align=not args.no_align,
            deghost=not args.no_deghost,
            ghost_threshold=args.ghost_threshold,
        )
        try:
            result = fuse_bracket(bdir, cfg)
        except Exception as exc:
            print(f"Error fusing {bdir.name}: {exc}", file=sys.stderr)
            return 1

        hdr_path = args.output_dir / f"{bdir.name}_hdr.png"
        cv2.imwrite(str(hdr_path), result.tonemapped_bgr)

        comp_path: Path | None = None
        if args.debug:
            comp_img = render_comparison_grid(result)
            comp_path = args.output_dir / f"{bdir.name}_comparison.png"
            cv2.imwrite(str(comp_path), comp_img)

        ghost_path: Path | None = None
        if args.compare_deghost:
            no_dg_cfg = HDRConfig(
                tonemap=args.tonemap,
                gamma=args.gamma,
                key=args.key,
                saturation=args.saturation,
                align=not args.no_align,
                deghost=False,
            )
            no_dg_res = fuse_bracket(bdir, no_dg_cfg)
            ghost_img = render_ghost_comparison(no_dg_res, result)
            ghost_path = args.output_dir / f"{bdir.name}_ghost_compare.png"
            cv2.imwrite(str(ghost_path), ghost_img)

        print_bracket_summary(result, hdr_path, comp_path, ghost_path)
        all_dicts.append(result.to_dict())

        if args.show:
            cv2.imshow(f"HDR Fusion - {bdir.name}", result.tonemapped_bgr)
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
