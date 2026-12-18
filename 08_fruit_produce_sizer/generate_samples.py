"""
Synthetic Calibrated Produce Generator (Project #08)
====================================================

Generates three deterministic test scenes with exact millimeter ground truth:
  1. sample_01_tomatoes_overhead.png  (4x3 10mm card + 4 varied tomatoes)
  2. sample_02_dates_angled.png       (18-deg perspective tilt + barrel distortion + 5 dates)
  3. sample_03_tomatoes_ruler.png     (15 cm metric ruler strip + 3 tomatoes)
Also saves:
  - synthetic_calibration.json (intrinsics K & dist used for scene 2)
  - ground_truth.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _draw_calibration_card(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    sq_px: int,
    inner_cols: int = 4,
    inner_rows: int = 3,
) -> None:
    """Draw a crisp black-and-white checkerboard card with white margin."""
    n_cols = inner_cols + 1  # 5 squares -> 4 inner corners
    n_rows = inner_rows + 1  # 4 squares -> 3 inner corners
    pad = int(round(sq_px * 0.45))
    card_w = n_cols * sq_px + 2 * pad
    card_h = n_rows * sq_px + 2 * pad
    cv2.rectangle(
        canvas,
        (x0 + 4, y0 + 5),
        (x0 + card_w + 4, y0 + card_h + 5),
        (168, 166, 162),
        -1,
    )
    cv2.rectangle(
        canvas, (x0, y0), (x0 + card_w, y0 + card_h), (242, 244, 246), -1
    )
    cv2.rectangle(canvas, (x0, y0), (x0 + card_w, y0 + card_h), (120, 125, 130), 1)
    for r in range(n_rows):
        for c in range(n_cols):
            if (r + c) % 2 == 0:
                px = x0 + pad + c * sq_px
                py = y0 + pad + r * sq_px
                cv2.rectangle(
                    canvas, (px, py), (px + sq_px, py + sq_px), (22, 24, 28), -1
                )


def _draw_metric_ruler(
    canvas: np.ndarray, x0: int, y0: int, length_mm: int, px_per_mm: float
) -> None:
    """Draw a realistic wooden 1mm / 5mm / 10mm metric ruler bar."""
    rw = int(round((length_mm + 8) * px_per_mm))
    rh = int(round(16 * px_per_mm))
    cv2.rectangle(canvas, (x0 + 3, y0 + 4), (x0 + rw + 3, y0 + rh + 4), (160, 158, 154), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + rw, y0 + rh), (168, 206, 232), -1)  # pale wood BGR
    cv2.rectangle(canvas, (x0, y0), (x0 + rw, y0 + rh), (110, 140, 165), 1)

    start_x = x0 + 4.0 * px_per_mm
    for mm in range(length_mm + 1):
        tx = int(round(start_x + mm * px_per_mm))
        if mm % 10 == 0:
            tick_len = int(round(6.5 * px_per_mm))
            thick = 2
            cv2.putText(
                canvas,
                str(mm // 10),
                (tx - 6, y0 + tick_len + int(4.5 * px_per_mm)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (30, 35, 42),
                1,
                cv2.LINE_AA,
            )
        elif mm % 5 == 0:
            tick_len = int(round(4.8 * px_per_mm))
            thick = 1
        else:
            tick_len = int(round(3.2 * px_per_mm))
            thick = 1
        cv2.line(canvas, (tx, y0 + 1), (tx, y0 + tick_len), (28, 30, 34), thick)


def _draw_shaded_tomato(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    base_bgr: tuple[int, int, int],
    angle_deg: float,
    with_calyx: bool = True,
) -> None:
    """Render a photorealistic 3D-shaded tomato with drop shadow, calyx star, and gloss."""
    h, w = canvas.shape[:2]
    # Soft drop shadow (low chroma so Lab-distance ignores it cleanly)
    shad = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(shad, (cx + 8, cy + 9), (int(rx * 1.02), int(ry * 0.96)), angle_deg, 0, 360, 0.24, -1)
    shad = cv2.GaussianBlur(shad, (21, 21), 6)
    canvas[:] = np.clip(canvas.astype(np.float32) * (1.0 - shad[:, :, None]), 0, 255).astype(
        np.uint8
    )

    # Fruit mask & radial 3D sphere shading
    pad = max(rx, ry) + 12
    x1, y1 = max(0, cx - pad), max(0, cy - pad)
    x2, y2 = min(w, cx + pad), min(h, cy + pad)
    patch = canvas[y1:y2, x1:x2].astype(np.float32)

    local_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.ellipse(local_mask, (cx - x1, cy - y1), (rx, ry), angle_deg, 0, 360, 255, -1)

    yy, xx = np.mgrid[y1:y2, x1:x2]
    dx = (xx - cx) / float(max(1, rx))
    dy = (yy - cy) / float(max(1, ry))
    # Rotate into local ellipse frame for clean shading
    rad = math.radians(angle_deg)
    lx = dx * math.cos(rad) + dy * math.sin(rad)
    ly = -dx * math.sin(rad) + dy * math.cos(rad)
    r2 = np.clip(lx * lx + ly * ly, 0.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    # Light source upper-left
    light = np.clip(0.58 + 0.44 * (-0.42 * lx - 0.50 * ly + 0.76 * nz), 0.38, 1.12)
    # Specular highlight
    spec = np.exp(-(((lx + 0.32) ** 2 + (ly + 0.34) ** 2) / 0.025)) * 75.0

    fruit_bgr = np.zeros_like(patch)
    for c in range(3):
        fruit_bgr[:, :, c] = np.clip(base_bgr[c] * light + spec, 0, 255)

    alpha = (cv2.GaussianBlur(local_mask.astype(np.float32), (3, 3), 0.7) / 255.0)[:, :, None]
    blended = fruit_bgr * alpha + patch * (1.0 - alpha)
    canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

    if with_calyx:
        # Subtle 5-point green calyx star at tomato crown
        for k in range(5):
            th = math.radians(angle_deg + k * 72 + 15)
            tip_x = int(round(cx + math.cos(th) * rx * 0.36))
            tip_y = int(round(cy + math.sin(th) * ry * 0.36))
            cv2.line(canvas, (cx, cy), (tip_x, tip_y), (42, 118, 52), 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), max(2, min(rx, ry) // 10), (36, 98, 42), -1)


def _draw_shaded_date(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    base_bgr: tuple[int, int, int],
    angle_deg: float,
) -> None:
    """Render an elongated palm date with subtle lengthwise wrinkle texture."""
    _draw_shaded_tomato(canvas, cx, cy, rx, ry, base_bgr, angle_deg, with_calyx=False)
    # Add light glossy longitudinal crease typical of fresh/cured dates
    rad = math.radians(angle_deg)
    dx = int(round(math.cos(rad) * rx * 0.55))
    dy = int(round(math.sin(rad) * rx * 0.55))
    hi_col = tuple(min(255, int(c * 1.18 + 14)) for c in base_bgr)
    cv2.line(canvas, (cx - dx, cy - dy), (cx + dx, cy + dy), hi_col, 2, cv2.LINE_AA)


def _table_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a subtly textured neutral matte worktop."""
    bg = np.full((h, w, 3), (222, 224, 226), dtype=np.float32)
    noise = rng.normal(0.0, 2.2, (h, w, 1)).astype(np.float32)
    # Gentle vignette
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - 0.5 * w) / (0.65 * w)) ** 2 + ((yy - 0.5 * h) / (0.65 * h)) ** 2
    vig = 1.0 - 0.08 * np.clip(r2, 0.0, 1.5)
    bg = np.clip(bg * vig[:, :, None] + noise, 0, 255).astype(np.uint8)
    return bg


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202608)

    # Known camera intrinsics for Scene 2 undistortion verification
    w, h = 1100, 760
    px_per_mm = 5.0  # 1 px = 0.20 mm
    fx = fy = 1150.0
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([[-0.18, 0.04, 0.0, 0.0, 0.0]], dtype=np.float64)

    calib_payload = {
        "K": K.tolist(),
        "dist": dist.tolist(),
        "image_size": [w, h],
        "reprojection_error_px": 0.0,
        "board_size": [4, 3],
        "square_mm": 10.0,
    }
    (out_dir / "synthetic_calibration.json").write_text(
        json.dumps(calib_payload, indent=2), encoding="utf-8"
    )

    gt_scenes: list[dict[str, Any]] = []

    def _distort_frame(img: np.ndarray) -> np.ndarray:
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        dst_pts = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 1, 2).astype(np.float32)
        undist_pts = cv2.undistortPoints(dst_pts, K, dist, P=K).reshape(h, w, 2)
        warped = cv2.remap(
            img,
            undist_pts[:, :, 0],
            undist_pts[:, :, 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return cv2.GaussianBlur(warped, (3, 3), 0.35)

    # ------------------------------------------------------------------
    # Scene 1: Overhead calibrated tomatoes (4x3 10mm card)
    # ------------------------------------------------------------------
    s1 = _table_background(h, w, rng)
    _draw_calibration_card(s1, x0=55, y0=55, sq_px=int(10.0 * px_per_mm))
    tomatoes_s1 = [
        {"cx": 450, "cy": 240, "L_mm": 32.0, "W_mm": 30.0, "bgr": (32, 42, 205), "ang": 15, "rip": "Red (Ripe)"},
        {"cx": 760, "cy": 250, "L_mm": 58.0, "W_mm": 55.0, "bgr": (28, 38, 212), "ang": -25, "rip": "Red (Ripe)"},
        {"cx": 400, "cy": 540, "L_mm": 74.0, "W_mm": 70.0, "bgr": (118, 122, 224), "ang": 10, "rip": "Pink (Semi-Ripe)"},
        {"cx": 790, "cy": 540, "L_mm": 52.0, "W_mm": 50.0, "bgr": (52, 162, 68), "ang": -10, "rip": "Green (Unripe)"},
    ]
    for t in tomatoes_s1:
        _draw_shaded_tomato(
            s1,
            t["cx"],
            t["cy"],
            int(round(0.5 * t["L_mm"] * px_per_mm)),
            int(round(0.5 * t["W_mm"] * px_per_mm)),
            t["bgr"],
            t["ang"],
        )
    s1 = _distort_frame(s1)
    cv2.imwrite(str(out_dir / "sample_01_tomatoes_overhead.png"), s1)
    gt_scenes.append(
        {
            "filename": "sample_01_tomatoes_overhead.png",
            "produce_type": "tomato",
            "ref_mode": "checkerboard",
            "true_px_per_mm": px_per_mm,
            "items": [
                {"length_mm": t["L_mm"], "width_mm": t["W_mm"], "ripeness": t["rip"]}
                for t in tomatoes_s1
            ],
        }
    )

    # ------------------------------------------------------------------
    # Scene 2: Perspective-tilted (~18 deg) + Barrel-distorted Egyptian Dates
    # ------------------------------------------------------------------
    flat = _table_background(h, w, rng)
    _draw_calibration_card(flat, x0=75, y0=85, sq_px=int(10.0 * px_per_mm))
    dates_s2 = [
        {"cx": 480, "cy": 215, "L_mm": 36.0, "W_mm": 20.0, "bgr": (42, 178, 224), "ang": 18, "rip": "Khalal (Yellow)"},
        {"cx": 790, "cy": 225, "L_mm": 44.0, "W_mm": 23.0, "bgr": (32, 92, 168), "ang": -22, "rip": "Rutab (Amber)"},
        {"cx": 380, "cy": 500, "L_mm": 52.0, "W_mm": 27.0, "bgr": (32, 46, 80), "ang": 8, "rip": "Tamr (Dark)"},
        {"cx": 660, "cy": 500, "L_mm": 48.0, "W_mm": 25.0, "bgr": (28, 86, 158), "ang": 35, "rip": "Rutab (Amber)"},
        {"cx": 885, "cy": 480, "L_mm": 38.0, "W_mm": 21.0, "bgr": (44, 182, 228), "ang": -40, "rip": "Khalal (Yellow)"},
    ]
    for d in dates_s2:
        _draw_shaded_date(
            flat,
            d["cx"],
            d["cy"],
            int(round(0.5 * d["L_mm"] * px_per_mm)),
            int(round(0.5 * d["W_mm"] * px_per_mm)),
            d["bgr"],
            d["ang"],
        )

    # Apply ~18-deg perspective tilt
    src_q = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    dst_q = np.array([[110, 75], [w - 115, 115], [w - 25, h - 45], [30, h - 65]], dtype=np.float32)
    H_tilt = cv2.getPerspectiveTransform(src_q, dst_q)
    tilted = cv2.warpPerspective(
        flat, H_tilt, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    s2_distorted = _distort_frame(tilted)
    cv2.imwrite(str(out_dir / "sample_02_dates_angled.png"), s2_distorted)
    gt_scenes.append(
        {
            "filename": "sample_02_dates_angled.png",
            "produce_type": "date",
            "ref_mode": "checkerboard",
            "true_px_per_mm": px_per_mm,
            "items": [
                {"length_mm": d["L_mm"], "width_mm": d["W_mm"], "ripeness": d["rip"]}
                for d in dates_s2
            ],
        }
    )

    # ------------------------------------------------------------------
    # Scene 3: Overhead Tomatoes with 16 cm Metric Ruler Strip
    # ------------------------------------------------------------------
    s3 = _table_background(h, w, rng)
    ruler_ppm = 5.4
    _draw_metric_ruler(s3, x0=75, y0=628, length_mm=165, px_per_mm=ruler_ppm)
    tomatoes_s3 = [
        {"cx": 195, "cy": 335, "L_mm": 40.0, "W_mm": 38.0, "bgr": (42, 118, 178), "ang": 20, "rip": "Breaker (Turning)"},
        {"cx": 500, "cy": 325, "L_mm": 58.0, "W_mm": 55.0, "bgr": (28, 36, 214), "ang": -12, "rip": "Red (Ripe)"},
        {"cx": 865, "cy": 320, "L_mm": 74.0, "W_mm": 70.0, "bgr": (26, 34, 210), "ang": 30, "rip": "Red (Ripe)"},
    ]
    for t in tomatoes_s3:
        _draw_shaded_tomato(
            s3,
            t["cx"],
            t["cy"],
            int(round(0.5 * t["L_mm"] * ruler_ppm)),
            int(round(0.5 * t["W_mm"] * ruler_ppm)),
            t["bgr"],
            t["ang"],
        )
    s3 = _distort_frame(s3)
    cv2.imwrite(str(out_dir / "sample_03_tomatoes_ruler.png"), s3)
    gt_scenes.append(
        {
            "filename": "sample_03_tomatoes_ruler.png",
            "produce_type": "tomato",
            "ref_mode": "ruler",
            "true_px_per_mm": ruler_ppm,
            "items": [
                {"length_mm": t["L_mm"], "width_mm": t["W_mm"], "ripeness": t["rip"]}
                for t in tomatoes_s3
            ],
        }
    )

    gt_path = out_dir / "ground_truth.json"
    gt_path.write_text(json.dumps({"scenes": gt_scenes}, indent=2), encoding="utf-8")
    print(f"Generated 3 calibrated scenes + synthetic_calibration.json + ground_truth.json in {out_dir}")


if __name__ == "__main__":
    main()
