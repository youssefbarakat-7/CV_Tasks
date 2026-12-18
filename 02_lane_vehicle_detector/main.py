"""
CLI Runner for Ring-Road Lane & Vehicle-Edge Detector (Project #02)
====================================================================

Usage examples:
  python main.py samples --output-dir outputs/samples --debug --save-json
  python main.py real_photos --output-dir outputs/real --debug --save-json
  python main.py real_photos/real_04_whiteCarLaneSwitch.jpg --output-dir outputs/real --debug
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lane_detector import (
    ClipSummary,
    FrameResult,
    LaneVehicleDetector,
    render_annotated_frame,
    render_pipeline_grid,
    render_robustness_report,
)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _pick_keyframe_score(res: FrameResult) -> float:
    """Prefer frames with both lanes, vehicle ahead, or peak departure event."""
    score = 0.0
    if res.both_lanes_detected:
        score += 3.0
    if res.left_lane is not None and not res.left_lane.is_interpolated:
        score += 1.0
    if res.right_lane is not None and not res.right_lane.is_interpolated:
        score += 1.0
    if res.vehicles:
        ego_hits = sum(1 for v in res.vehicles if v.in_ego_lane)
        score += 2.0 + 1.5 * ego_hits
    if res.departure_status in ("LEFT_DEPARTURE", "RIGHT_DEPARTURE"):
        score += 2.5
    return score


def _summarize_clip(
    name: str,
    media_type: str,
    width: int,
    height: int,
    fps: float,
    results: list[FrameResult],
) -> ClipSummary:
    n = max(1, len(results))
    lighting_counts = Counter(r.lighting for r in results)
    lighting_majority = lighting_counts.most_common(1)[0][0] if results else "day"
    mean_luma = float(np.mean([r.mean_luma for r in results])) if results else 0.0

    both_cnt = sum(1 for r in results if r.both_lanes_detected)
    left_cnt = sum(1 for r in results if r.left_lane is not None)
    right_cnt = sum(1 for r in results if r.right_lane is not None)
    interp_cnt = sum(
        1
        for r in results
        if (r.left_lane is not None and r.left_lane.is_interpolated)
        or (r.right_lane is not None and r.right_lane.is_interpolated)
    )
    dep_cnt = sum(
        1
        for r in results
        if r.departure_status in ("LEFT_DEPARTURE", "RIGHT_DEPARTURE")
    )

    # Frame-to-frame lateral jitter on detected lane center (std of consecutive diffs)
    centers = [r.lane_center_px for r in results if r.lane_center_px is not None]
    if len(centers) >= 3:
        diffs = np.diff(np.asarray(centers, dtype=np.float64))
        jitter = float(np.std(diffs))
    else:
        jitter = 0.0

    veh_frames = sum(1 for r in results if len(r.vehicles) > 0)
    ego_veh_frames = sum(
        1 for r in results if any(v.in_ego_lane for v in r.vehicles)
    )
    avg_veh = float(np.mean([len(r.vehicles) for r in results])) if results else 0.0

    return ClipSummary(
        name=name,
        media_type=media_type,
        lighting_majority=lighting_majority,
        total_frames=len(results),
        width=width,
        height=height,
        fps=fps,
        mean_luma=mean_luma,
        both_lanes_rate_pct=100.0 * both_cnt / n,
        left_lane_rate_pct=100.0 * left_cnt / n,
        right_lane_rate_pct=100.0 * right_cnt / n,
        interpolated_frame_rate_pct=100.0 * interp_cnt / n,
        departure_rate_pct=100.0 * dep_cnt / n,
        departure_events=dep_cnt,
        lane_jitter_px=jitter,
        vehicle_frame_rate_pct=100.0 * veh_frames / n,
        ego_lane_vehicle_frames=ego_veh_frames,
        avg_vehicles_per_frame=avg_veh,
    )


def _process_video(
    video_path: Path,
    out_dir: Path,
    detector: LaneVehicleDetector,
    debug: bool,
    save_video: bool,
    max_frames: int,
) -> tuple[ClipSummary, list[FrameResult]]:
    detector.reset()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    stem = video_path.stem

    writer = None
    if save_video:
        out_mp4 = out_dir / f"{stem}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (width, height))

    results: list[FrameResult] = []
    best_score = -1.0
    best_frame: np.ndarray | None = None
    best_res: FrameResult | None = None
    best_dbg: dict[str, Any] | None = None

    idx = 0
    while True:
        if max_frames > 0 and idx >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break

        res, dbg = detector.process_frame(frame, is_video=True, return_debug=debug)
        annotated = render_annotated_frame(frame, res)
        if writer is not None:
            writer.write(annotated)

        results.append(res)
        sc = _pick_keyframe_score(res)
        # Mild preference for frames after EMA warm-up (idx >= 15)
        if idx >= 15:
            sc += 0.5
        if sc > best_score:
            best_score = sc
            best_frame = frame.copy()
            best_res = res
            best_dbg = dbg

        idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    if best_frame is not None and best_res is not None:
        key_annotated = render_annotated_frame(best_frame, best_res)
        cv2.imwrite(str(out_dir / f"{stem}_keyframe.png"), key_annotated)
        if debug and best_dbg is not None:
            grid = render_pipeline_grid(best_frame, best_res, best_dbg)
            cv2.imwrite(str(out_dir / f"{stem}_pipeline.png"), grid)

    summary = _summarize_clip(
        name=video_path.name,
        media_type="video",
        width=width,
        height=height,
        fps=fps,
        results=results,
    )
    return summary, results


def _process_image(
    img_path: Path,
    out_dir: Path,
    detector: LaneVehicleDetector,
    debug: bool,
) -> tuple[ClipSummary, list[FrameResult]]:
    detector.reset()
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Unable to read image: {img_path}")

    h, w = img.shape[:2]
    stem = img_path.stem
    res, dbg = detector.process_frame(img, is_video=False, return_debug=debug)
    annotated = render_annotated_frame(img, res)
    cv2.imwrite(str(out_dir / f"{stem}_result.png"), annotated)
    if debug and dbg is not None:
        grid = render_pipeline_grid(img, res, dbg)
        cv2.imwrite(str(out_dir / f"{stem}_pipeline.png"), grid)

    summary = _summarize_clip(
        name=img_path.name,
        media_type="image",
        width=w,
        height=h,
        fps=0.0,
        results=[res],
    )
    return summary, [res]


def _day_vs_night_aggregates(summaries: list[ClipSummary]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in ("day", "night"):
        group = [s for s in summaries if s.lighting_majority == mode]
        if not group:
            continue
        out[mode] = {
            "clip_count": len(group),
            "total_frames": sum(s.total_frames for s in group),
            "avg_both_lanes_rate_pct": round(
                float(np.mean([s.both_lanes_rate_pct for s in group])), 2
            ),
            "avg_lane_jitter_px": round(
                float(np.mean([s.lane_jitter_px for s in group])), 2
            ),
            "avg_vehicle_frame_rate_pct": round(
                float(np.mean([s.vehicle_frame_rate_pct for s in group])), 2
            ),
            "avg_mean_luma": round(float(np.mean([s.mean_luma for s in group])), 2),
        }
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classical Ring-Road Lane & Vehicle-Edge Detector CLI."
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to a video file, image file, or directory containing dashcam clips/images.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to write annotated videos, keyframe PNGs, and JSON summaries.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save 2x2 explainable pipeline diagnostic grids (*_pipeline.png).",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Save structured per-clip + per-frame results and Day/Night report to results.json.",
    )
    parser.add_argument(
        "--lighting",
        choices=["auto", "day", "night"],
        default="auto",
        help="Force day/night tuning or auto-detect per frame (default: auto).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.35,
        help="Temporal EMA smoothing weight in [0.05, 1.0] (default: 0.35).",
    )
    parser.add_argument(
        "--departure-thresh",
        type=float,
        default=0.45,
        help="Lane departure warning threshold in meters from lane center (default: 0.45).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to process per video (0 = process full clip).",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip writing *_annotated.mp4 files (still exports keyframes, grids, and JSON).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"Input path not found: {in_path}")

    if in_path.is_dir():
        inputs = sorted(
            [
                p
                for p in in_path.iterdir()
                if p.is_file() and p.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS)
            ]
        )
    else:
        inputs = [in_path]

    if not inputs:
        raise RuntimeError(f"No supported video or image files found in: {in_path}")

    detector = LaneVehicleDetector(
        alpha=args.alpha,
        departure_thresh_m=args.departure_thresh,
        lighting_mode=args.lighting,
    )

    summaries: list[ClipSummary] = []
    json_clips: list[dict[str, Any]] = []

    for item in inputs:
        ext = item.suffix.lower()
        if ext in VIDEO_EXTS:
            summary, frame_results = _process_video(
                item,
                out_dir=out_dir,
                detector=detector,
                debug=args.debug,
                save_video=not args.no_video,
                max_frames=args.max_frames,
            )
        elif ext in IMAGE_EXTS:
            summary, frame_results = _process_image(
                item, out_dir=out_dir, detector=detector, debug=args.debug
            )
        else:
            continue

        summaries.append(summary)
        json_clips.append(
            {
                "summary": summary.to_dict(),
                "frames": [r.to_dict() for r in frame_results],
            }
        )
        print(
            f"[{summary.lighting_majority.upper():5s}] {summary.name:30s} | "
            f"frames={summary.total_frames:3d} | both_lanes={summary.both_lanes_rate_pct:5.1f}% | "
            f"jitter={summary.lane_jitter_px:4.1f}px | depart={summary.departure_rate_pct:5.1f}% | "
            f"veh={summary.vehicle_frame_rate_pct:5.1f}%"
        )

    if len(summaries) > 1:
        report_img = render_robustness_report(summaries)
        cv2.imwrite(str(out_dir / "robustness_report.png"), report_img)

    if args.save_json:
        payload = {
            "config": {
                "alpha": args.alpha,
                "departure_thresh_m": args.departure_thresh,
                "lighting_mode": args.lighting,
            },
            "day_vs_night": _day_vs_night_aggregates(summaries),
            "clips": json_clips,
        }
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved JSON summary to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
