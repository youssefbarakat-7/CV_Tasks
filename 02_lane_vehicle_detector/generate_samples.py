"""
Synthetic Cairo Ring-Road Day & Night Dashcam Generator
=======================================================

Creates two realistic 960x540 @ 25 fps, 90-frame MP4 clips with exact
ground-truth lane geometry, deliberate lane drift (triggering left/right
lane-departure warnings), and a cruising sedan ahead in the ego lane:
  - sample_01_ringroad_day.mp4
  - sample_02_ringroad_night.mp4
  - ground_truth.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

WIDTH = 960
HEIGHT = 540
FPS = 25.0
NUM_FRAMES = 90
HORIZON_Y = 308  # 0.57 * HEIGHT
LANE_HALF_W_BOT = 240.0  # 480 px lane width at bottom (~3.7 m)
LANE_HALF_W_TOP = 32.0   # 64 px lane width near horizon
DEPART_THRESH_M = 0.45
STANDARD_LANE_WIDTH_M = 3.7


def _drift_schedule(frame_idx: int) -> float:
    """
    Smooth lateral vehicle shift in pixels relative to lane center.
    Positive offset_m = vehicle drifted right (lane center moved left in image).
    Returns shift_m in meters: centered -> right drift -> centered -> left drift.
    """
    if frame_idx < 20:
        return 0.0
    if frame_idx < 45:
        t = (frame_idx - 20) / 24.0
        return 0.72 * np.sin(np.pi * t)
    if frame_idx < 55:
        return 0.0
    if frame_idx < 82:
        t = (frame_idx - 55) / 26.0
        return -0.70 * np.sin(np.pi * t)
    return 0.0


def _draw_sedan_rear(
    img: np.ndarray,
    cx: int,
    bot_y: int,
    car_w: int,
    car_h: int,
    night: bool,
) -> tuple[int, int, int, int]:
    """Draw a detailed rear-view passenger sedan with clear bumpers, glass, and lights."""
    x1 = cx - car_w // 2
    y1 = bot_y - car_h
    x2 = cx + car_w // 2
    y2 = bot_y

    # Shadow underneath chassis
    shadow_col = (12, 12, 14) if night else (40, 42, 46)
    cv2.ellipse(img, (cx, y2 + 2), (int(car_w * 0.48), 7), 0, 0, 360, shadow_col, -1)

    # Tires
    tire_w = max(8, car_w // 7)
    tire_h = max(8, car_h // 5)
    tire_col = (16, 16, 18) if night else (26, 26, 30)
    cv2.rectangle(img, (x1 + 3, y2 - tire_h), (x1 + 3 + tire_w, y2), tire_col, -1)
    cv2.rectangle(img, (x2 - 3 - tire_w, y2 - tire_h), (x2 - 3, y2), tire_col, -1)

    # Lower body / trunk (distinct silver/champagne at day, dark slate at night)
    body_top = y1 + int(car_h * 0.36)
    body_bot = y2 - int(car_h * 0.12)
    body_col = (72, 76, 86) if night else (182, 186, 194)
    bumper_col = (44, 46, 54) if night else (105, 108, 118)
    cv2.rectangle(img, (x1, body_top), (x2, body_bot), body_col, -1)
    cv2.rectangle(img, (x1, body_top), (x2, body_bot), (22, 24, 28), 2)

    # Lower bumper
    cv2.rectangle(
        img, (x1 + 2, body_bot - int(car_h * 0.14)), (x2 - 2, body_bot), bumper_col, -1
    )

    # Cabin & rear windshield trapezoid
    inset = int(car_w * 0.16)
    cabin_pts = np.array(
        [
            [
                (x1 + inset, y1),
                (x2 - inset, y1),
                (x2 - int(car_w * 0.05), body_top),
                (x1 + int(car_w * 0.05), body_top),
            ]
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, cabin_pts, body_col)
    cv2.polylines(img, cabin_pts, True, (22, 24, 28), 2)

    win_pts = np.array(
        [
            [
                (x1 + inset + 5, y1 + 4),
                (x2 - inset - 5, y1 + 4),
                (x2 - int(car_w * 0.09), body_top - 3),
                (x1 + int(car_w * 0.09), body_top - 3),
            ]
        ],
        dtype=np.int32,
    )
    win_col = (18, 22, 30) if night else (52, 62, 74)
    cv2.fillPoly(img, win_pts, win_col)

    # License plate
    pw, ph = max(16, int(car_w * 0.22)), max(6, int(car_h * 0.11))
    px1, py1 = cx - pw // 2, body_top + int(car_h * 0.16)
    plate_col = (185, 192, 200) if night else (238, 240, 244)
    cv2.rectangle(img, (px1, py1), (px1 + pw, py1 + ph), plate_col, -1)
    cv2.rectangle(img, (px1, py1), (px1 + pw, py1 + ph), (45, 70, 120), 1)

    # Tail lights (glowing red at night, crisp red lenses at day)
    tl_w = max(9, int(car_w * 0.15))
    tl_h = max(6, int(car_h * 0.13))
    tl_y = body_top + int(car_h * 0.06)
    if night:
        # Soft red bloom halo
        halo = np.zeros_like(img)
        cv2.circle(halo, (x1 + tl_w // 2 + 4, tl_y + tl_h // 2), 18, (25, 25, 210), -1)
        cv2.circle(halo, (x2 - tl_w // 2 - 4, tl_y + tl_h // 2), 18, (25, 25, 210), -1)
        halo = cv2.GaussianBlur(halo, (25, 25), 0)
        img[:] = np.clip(img.astype(np.int16) + halo, 0, 255).astype(np.uint8)
        tl_col = (70, 70, 255)
    else:
        tl_col = (40, 40, 210)
    cv2.rectangle(img, (x1 + 3, tl_y), (x1 + 3 + tl_w, tl_y + tl_h), tl_col, -1)
    cv2.rectangle(img, (x2 - 3 - tl_w, tl_y), (x2 - 3, tl_y + tl_h), tl_col, -1)

    return (x1, y1, car_w, car_h)


def _render_clip(out_path: Path, night: bool, rng: np.random.Generator) -> dict:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_path}")

    # Fixed asphalt grain pattern so texture scrolls smoothly without temporal noise
    road_grain = rng.normal(0.0, 5.5 if not night else 3.0, (HEIGHT, WIDTH, 1)).astype(
        np.float32
    )

    gt_frames = []
    for fidx in range(NUM_FRAMES):
        shift_m = float(_drift_schedule(fidx))
        # Vehicle drifts by +shift_m relative to lane => lane center shifts by -shift_px
        lane_width_bot = 2.0 * LANE_HALF_W_BOT
        shift_px_bot = -(shift_m / STANDARD_LANE_WIDTH_M) * lane_width_bot
        shift_px_top = shift_px_bot * (LANE_HALF_W_TOP / LANE_HALF_W_BOT) * 0.45

        lane_cx_bot = 0.5 * WIDTH + shift_px_bot
        lane_cx_top = 0.5 * WIDTH + shift_px_top
        xl_bot = lane_cx_bot - LANE_HALF_W_BOT
        xr_bot = lane_cx_bot + LANE_HALF_W_BOT
        xl_top = lane_cx_top - LANE_HALF_W_TOP
        xr_top = lane_cx_top + LANE_HALF_W_TOP

        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

        # Sky & Cairo Ring-Road desert horizon
        if night:
            frame[:HORIZON_Y, :] = (16, 14, 18)
            # Subtle warm streetlight poles & halo dots receding along left divider
            for k in range(5):
                phase = ((k * 0.22 - (fidx * 0.015)) % 1.0)
                t = phase ** 1.7
                ly = int(HORIZON_Y - 12 - 90 * t)
                lx = int(lane_cx_top - 42 - 220 * t)
                if 15 < lx < WIDTH - 15 and 15 < ly < HORIZON_Y:
                    cv2.circle(frame, (lx, ly), max(2, int(4 * t)), (110, 175, 235), -1)
        else:
            # Sunlit warm Cairo sky gradient + distant concrete buildings silhouette
            sky_grad = np.linspace(0.0, 1.0, HORIZON_Y)[:, None, None]
            sky_col = (1 - sky_grad) * np.array([218, 178, 142]) + sky_grad * np.array(
                [210, 206, 204]
            )
            frame[:HORIZON_Y, :] = sky_col.astype(np.uint8)
            # Low concrete skyline along horizon
            for bx in range(0, WIDTH, 52):
                bh = 12 + ((bx * 37) % 24)
                cv2.rectangle(
                    frame,
                    (bx, HORIZON_Y - bh),
                    (bx + 46, HORIZON_Y),
                    (172, 168, 164),
                    -1,
                )

        # Highway asphalt slab
        asphalt_col = (24, 24, 28) if night else (92, 92, 96)
        frame[HORIZON_Y:, :] = asphalt_col

        # Left concrete median jersey barrier (Ring Road feature)
        med_pts = np.array(
            [
                [
                    (0, HEIGHT),
                    (0, HORIZON_Y + 6),
                    (int(xl_top - 22), HORIZON_Y),
                    (int(xl_bot - 110), HEIGHT),
                ]
            ],
            dtype=np.int32,
        )
        med_col = (34, 34, 38) if night else (152, 148, 142)
        cv2.fillPoly(frame, med_pts, med_col)

        # Right shoulder
        sh_pts = np.array(
            [
                [
                    (int(xr_bot + 135), HEIGHT),
                    (int(xr_top + 38), HORIZON_Y),
                    (WIDTH, HORIZON_Y + 8),
                    (WIDTH, HEIGHT),
                ]
            ],
            dtype=np.int32,
        )
        sh_col = (28, 28, 32) if night else (128, 122, 114)
        cv2.fillPoly(frame, sh_pts, sh_col)

        # Add scrolling grain texture to asphalt
        scroll_y = (fidx * 14) % HEIGHT
        rolled_grain = np.roll(road_grain, scroll_y, axis=0)
        asphalt_patch = frame[HORIZON_Y:, :].astype(np.float32) + rolled_grain[HORIZON_Y:, :]
        frame[HORIZON_Y:, :] = np.clip(asphalt_patch, 0, 255).astype(np.uint8)

        # Night headlight illumination cone on the asphalt
        if night:
            y_grid, x_grid = np.mgrid[HORIZON_Y:HEIGHT, 0:WIDTH]
            t_depth = (y_grid - HORIZON_Y) / float(HEIGHT - HORIZON_Y)
            beam_half_w = 55.0 + 335.0 * t_depth
            dist_from_beam = np.abs(x_grid - 0.5 * WIDTH) / beam_half_w
            cone = np.clip(1.0 - dist_from_beam ** 1.6, 0.0, 1.0) * (0.28 + 0.72 * t_depth)
            boost = np.stack(
                [cone * 42.0, cone * 48.0, cone * 50.0], axis=-1
            )  # slightly warm headlight tint
            lit = np.clip(frame[HORIZON_Y:, :].astype(np.float32) + boost, 0, 255)
            frame[HORIZON_Y:, :] = lit.astype(np.uint8)

        # Solid yellow left lane marking (perspective polygon)
        y_col_left = (48, 185, 225) if night else (50, 205, 245)
        for y0_frac, y1_frac in [(0.02, 1.0)]:
            ya = int(HORIZON_Y + y0_frac * (HEIGHT - HORIZON_Y))
            yb = int(HORIZON_Y + y1_frac * (HEIGHT - HORIZON_Y))
            ta = (ya - HORIZON_Y) / float(HEIGHT - HORIZON_Y)
            tb = (yb - HORIZON_Y) / float(HEIGHT - HORIZON_Y)
            xa = xl_top + ta * (xl_bot - xl_top)
            xb = xl_top + tb * (xl_bot - xl_top)
            wa = 2.0 + 8.0 * ta
            wb = 2.0 + 8.0 * tb
            pts = np.array(
                [
                    [
                        (int(xa - wa / 2), ya),
                        (int(xa + wa / 2), ya),
                        (int(xb + wb / 2), yb),
                        (int(xb - wb / 2), yb),
                    ]
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(frame, pts, y_col_left)

        # Dashed white right lane marking + adjacent far-right line
        w_col = (210, 215, 222) if night else (242, 244, 246)
        phase_scroll = (fidx * 0.085) % 0.25
        for k in range(5):
            t0 = k * 0.25 + phase_scroll - 0.10
            t1 = t0 + 0.125
            t0_c = max(0.02, t0)
            t1_c = min(1.0, t1)
            if t1_c <= t0_c:
                continue
            ya = int(HORIZON_Y + t0_c * (HEIGHT - HORIZON_Y))
            yb = int(HORIZON_Y + t1_c * (HEIGHT - HORIZON_Y))
            xa = xr_top + t0_c * (xr_bot - xr_top)
            xb = xr_top + t1_c * (xr_bot - xr_top)
            wa = 2.0 + 8.0 * t0_c
            wb = 2.0 + 8.0 * t1_c
            pts = np.array(
                [
                    [
                        (int(xa - wa / 2), ya),
                        (int(xa + wa / 2), ya),
                        (int(xb + wb / 2), yb),
                        (int(xb - wb / 2), yb),
                    ]
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(frame, pts, w_col)

        # Sedan driving ahead in ego lane (smooth depth oscillation between medium & close)
        prog = 0.5 + 0.5 * np.sin(fidx * 0.06)
        car_bot_y = int(376 + 28 * prog)  # 376..404 px
        t_car = (car_bot_y - HORIZON_Y) / float(HEIGHT - HORIZON_Y)
        car_cx = int(round((lane_cx_top + t_car * (lane_cx_bot - lane_cx_top)) + 4 * np.sin(fidx * 0.1)))
        car_w = int(round(68 + 26 * t_car))
        car_h = int(round(car_w * 0.68))
        veh_bbox = _draw_sedan_rear(frame, car_cx, car_bot_y, car_w, car_h, night=night)

        # Slight sensor compression/blur realism
        frame = cv2.GaussianBlur(frame, (3, 3), 0.45)
        writer.write(frame)

        exp_dep = "CENTERED"
        if shift_m < -DEPART_THRESH_M:
            exp_dep = "LEFT_DEPARTURE"
        elif shift_m > DEPART_THRESH_M:
            exp_dep = "RIGHT_DEPARTURE"

        gt_frames.append(
            {
                "frame_idx": fidx,
                "lighting": "night" if night else "day",
                "lane_center_px": round(float(lane_cx_bot), 2),
                "offset_m": round(float(shift_m), 3),
                "expected_departure": exp_dep,
                "vehicle_bbox": [int(v) for v in veh_bbox],
            }
        )

    writer.release()
    return {
        "filename": out_path.name,
        "lighting": "night" if night else "day",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "num_frames": NUM_FRAMES,
        "frames": gt_frames,
    }


def main() -> None:
    samples_dir = Path(__file__).resolve().parent / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202602)

    day_meta = _render_clip(samples_dir / "sample_01_ringroad_day.mp4", night=False, rng=rng)
    night_meta = _render_clip(samples_dir / "sample_02_ringroad_night.mp4", night=True, rng=rng)

    gt_path = samples_dir / "ground_truth.json"
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump({"clips": [day_meta, night_meta]}, f, indent=2)

    print(f"Generated {day_meta['filename']} ({day_meta['num_frames']} frames)")
    print(f"Generated {night_meta['filename']} ({night_meta['num_frames']} frames)")
    print(f"Saved ground truth to {gt_path}")


if __name__ == "__main__":
    main()
