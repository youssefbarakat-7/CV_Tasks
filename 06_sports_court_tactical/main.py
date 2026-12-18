"""CLI entry point for Project #06: Sports Court Line Detector & Top-Down Tactical View."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from court_tactical import (
    COURT_TEMPLATES,
    CourtResult,
    MarkedPoint,
    analyze_court,
    render_pipeline_visual,
    render_tactical_comparison,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Detect court lines, warp to top-down tactical view, and project player/ball positions."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a court photo or a directory of court photos.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "outputs",
        help="Directory for tactical outputs (default: ./outputs).",
    )
    parser.add_argument(
        "--court",
        choices=sorted(COURT_TEMPLATES.keys()),
        default=None,
        help="Court template type (default: from .meta.json or futsal).",
    )
    parser.add_argument(
        "--points",
        type=str,
        default=None,
        help='Semicolon-separated points "x,y,label,kind;..." (e.g. "420,510,P1,player;610,480,Ball,ball").',
    )
    parser.add_argument(
        "--click-points",
        action="store_true",
        help="Interactively click player/ball locations in an OpenCV window before projecting.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also save 2x2 *_pipeline.png stage visualization.",
    )
    parser.add_argument(
        "--save-json",
        nargs="?",
        const="AUTO",
        default=None,
        help="Save court homography and projected coordinates JSON.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display each tactical comparison in an OpenCV window.",
    )
    return parser.parse_args(argv)


def parse_points_arg(raw: str | None) -> list[MarkedPoint] | None:
    if not raw:
        return None
    pts: list[MarkedPoint] = []
    for idx, chunk in enumerate(raw.split(";"), start=1):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.split(",")]
        if len(parts) < 2:
            raise ValueError(f"Invalid point spec '{chunk}'; expected x,y[,label[,kind]].")
        x, y = float(parts[0]), float(parts[1])
        label = parts[2] if len(parts) >= 3 and parts[2] else f"P{idx}"
        kind = parts[3] if len(parts) >= 4 and parts[3] else ("ball" if "ball" in label.lower() else "player")
        pts.append(MarkedPoint(x=x, y=y, label=label, kind=kind))
    return pts


def collect_points_interactive(img_path: Path) -> list[MarkedPoint]:
    img = cv2.imread(str(img_path))
    if img is None:
        return []
    clicked: list[MarkedPoint] = []
    vis = img.copy()
    win = f"Click Players (Left) / Ball (Right), Enter when done - {img_path.name}"

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            lbl = f"P{sum(1 for c in clicked if c.kind == 'player') + 1}"
            clicked.append(MarkedPoint(float(x), float(y), lbl, "player"))
            cv2.circle(vis, (x, y), 7, (45, 75, 245), -1, cv2.LINE_AA)
            cv2.putText(vis, lbl, (x + 8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (45, 75, 245), 2)
            cv2.imshow(win, vis)
        elif event == cv2.EVENT_RBUTTONDOWN:
            clicked.append(MarkedPoint(float(x), float(y), "Ball", "ball"))
            cv2.circle(vis, (x, y), 7, (0, 215, 255), -1, cv2.LINE_AA)
            cv2.putText(vis, "Ball", (x + 8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)
            cv2.imshow(win, vis)

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    cv2.imshow(win, vis)
    cv2.waitKey(0)
    cv2.destroyWindow(win)
    return clicked


def collect_images(input_path: Path) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [input_path]

    imgs = sorted(
        p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not imgs:
        raise ValueError(f"No court images found in directory: {input_path}")
    return imgs


def print_summary(
    result: CourtResult, tactical_path: Path, pipeline_path: Path | None
) -> None:
    c_str = ", ".join(f"({x:.0f},{y:.0f})" for x, y in result.detected_corners)
    print("=" * 72)
    print(f"Court Photo : {result.image_path.name} [{result.court_type}, {result.detection_method}]")
    print(f"Corners     : [{c_str}]")
    if result.projected_points:
        print("Projections :")
        for p in result.projected_points:
            print(f"  - {p.label:<6} ({p.kind:<6}) px=({p.src_x:6.1f},{p.src_y:6.1f}) -> court=({p.x_m:5.2f}m, {p.y_m:5.2f}m)")
    print(f"Tactical    : {tactical_path}")
    if pipeline_path is not None:
        print(f"Pipeline    : {pipeline_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        img_paths = collect_images(args.input)
        cli_points = parse_points_arg(args.points)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_dicts: list[dict] = []

    for ipath in img_paths:
        pts = collect_points_interactive(ipath) if args.click_points else cli_points
        try:
            res = analyze_court(ipath, court_type=args.court, points=pts)
        except Exception as exc:
            print(f"Error processing {ipath.name}: {exc}", file=sys.stderr)
            return 1

        tac_img = render_tactical_comparison(res)
        tac_path = args.output_dir / f"{ipath.stem}_tactical.png"
        cv2.imwrite(str(tac_path), tac_img)

        pipe_path: Path | None = None
        if args.debug:
            pipe_img = render_pipeline_visual(res)
            pipe_path = args.output_dir / f"{ipath.stem}_pipeline.png"
            cv2.imwrite(str(pipe_path), pipe_img)

        print_summary(res, tac_path, pipe_path)
        all_dicts.append(res.to_dict())

        if args.show:
            cv2.imshow(f"Tactical View - {ipath.name}", tac_img)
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
        print(f"JSON saved  : {json_path}")

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
