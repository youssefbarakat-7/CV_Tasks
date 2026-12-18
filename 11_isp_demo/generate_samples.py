"""Generate deterministic 12-bit simulated-Bayer samples + reference JPEGs for Project #11."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from isp import simulate_bayer_from_rgb


def _render_macbeth_chart(w: int = 1200, h: int = 840) -> np.ndarray:
    """Render a 24-patch Macbeth ColorChecker + neutral ramp in BGR uint8."""
    canvas = np.full((h, w, 3), (38, 40, 44), dtype=np.uint8)
    # Classic 4x6 sRGB ColorChecker values (converted to BGR)
    macbeth_rgb = [
        (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
        (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
        (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
        (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
    ]

    pad_x, pad_y = 90, 75
    gap = 20
    cols, rows = 6, 4
    pw = (w - 2 * pad_x - (cols - 1) * gap) // cols
    ph = (h - 2 * pad_y - 95 - (rows - 1) * gap) // rows

    for idx, (r, g, b) in enumerate(macbeth_rgb):
        row, col = divmod(idx, cols)
        x0 = pad_x + col * (pw + gap)
        y0 = pad_y + row * (ph + gap)
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (b, g, r), -1)

    # Bottom continuous neutral grayscale ramp
    ramp_y0, ramp_y1 = h - 105, h - 45
    ramp = np.linspace(15, 245, w - 2 * pad_x, dtype=np.uint8)
    for c in range(3):
        canvas[ramp_y0:ramp_y1, pad_x : w - pad_x, c] = ramp[None, :]

    cv2.putText(
        canvas,
        "ColorChecker 24-Patch ISP Reference",
        (pad_x, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (235, 238, 242),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _render_desert_pyramids(w: int = 1200, h: int = 800, rng: np.random.Generator | None = None) -> np.ndarray:
    """Render a stylized desert pyramids scene with bright sky and deep foreground shadow."""
    rng = rng or np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Sky gradient (BGR)
    t_sky = np.clip(yy / (0.58 * h), 0.0, 1.0)
    sky = np.zeros((h, w, 3), dtype=np.float32)
    sky[:, :, 0] = 235 - 55 * t_sky
    sky[:, :, 1] = 175 + 45 * t_sky
    sky[:, :, 2] = 105 + 125 * t_sky

    # Sun glow
    sun_dist = np.sqrt((xx - 250.0) ** 2 + (yy - 165.0) ** 2)
    glow = np.exp(-(sun_dist ** 2) / (2.0 * 95.0 ** 2))
    sky[:, :, 0] += 40 * glow
    sky[:, :, 1] += 75 * glow
    sky[:, :, 2] += 95 * glow

    # Desert sand dunes below horizon
    horizon = 0.56 * h + 18.0 * np.sin(xx / 180.0)
    sand_mask = yy >= horizon
    sand_noise = rng.normal(0.0, 3.0, size=(h, w))
    sand_bgr = np.zeros((h, w, 3), dtype=np.float32)
    sand_bgr[:, :, 0] = 92 + sand_noise
    sand_bgr[:, :, 1] = 165 + sand_noise
    sand_bgr[:, :, 2] = 216 + sand_noise

    # Foreground dark shadow strip on bottom-right
    fg_shadow = 1.0 - 0.55 * (1.0 / (1.0 + np.exp(-((yy - 0.78 * h) + 0.18 * (xx - 600.0)) / 32.0)))
    sand_bgr *= fg_shadow[:, :, None]

    scene = sky.copy()
    scene[sand_mask] = sand_bgr[sand_mask]
    scene_u8 = np.clip(scene, 0, 255).astype(np.uint8)

    # Three pyramids (lit left face, shadowed right face)
    pyramids = [
        ((470, 210), (240, 470), (670, 475), (710, 455)),
        ((790, 255), (610, 475), (950, 480), (985, 462)),
        ((1015, 325), (900, 480), (1110, 482), (1135, 470)),
    ]
    for apex, bl, br_mid, br_far in pyramids:
        cv2.fillPoly(scene_u8, [np.array([apex, bl, br_mid], np.int32)], (105, 175, 224))
        cv2.fillPoly(scene_u8, [np.array([apex, br_mid, br_far], np.int32)], (58, 102, 138))

    return scene_u8


def _render_color_stripes(w: int = 1200, h: int = 800) -> np.ndarray:
    """Render fine frequency bars, neutral test patches, and a color wheel for demosaic inspection."""
    canvas = np.full((h, w, 3), (128, 128, 128), dtype=np.uint8)

    # Top-left vertical/horizontal resolution bars
    for i in range(0, 360, 8):
        col = (240, 240, 240) if (i // 8) % 2 == 0 else (22, 22, 22)
        cv2.rectangle(canvas, (60 + i, 70), (60 + i + 4, 340), col, -1)
    for j in range(0, 280, 8):
        col = (240, 240, 240) if (j // 8) % 2 == 0 else (22, 22, 22)
        cv2.rectangle(canvas, (60, 410 + j), (420, 410 + j + 4), col, -1)

    # Right-side HSV color wheel
    cx, cy, rad = 820, 390, 250
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    angle = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    wheel_mask = dist <= rad

    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[:, :, 0] = np.clip(angle / 2.0, 0, 179).astype(np.uint8)
    hsv[:, :, 1] = np.clip((dist / rad) * 255.0, 0, 255).astype(np.uint8)
    hsv[:, :, 2] = 240
    wheel_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    canvas[wheel_mask] = wheel_bgr[wheel_mask]
    cv2.circle(canvas, (cx, cy), rad, (35, 35, 35), 3, cv2.LINE_AA)

    return canvas


def build_samples(samples_dir: Path) -> list[str]:
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    scenes = [
        ("sample_01_macbeth_chart", _render_macbeth_chart()),
        ("sample_02_desert_pyramids", _render_desert_pyramids(rng=rng)),
        ("sample_03_color_stripes", _render_color_stripes()),
    ]

    created: list[str] = []
    for name, bgr_ref in scenes:
        ref_name = f"{name}_ref.jpg"
        raw_name = f"{name}.png"
        meta_name = f"{name}.meta.json"

        cv2.imwrite(str(samples_dir / ref_name), bgr_ref, [cv2.IMWRITE_JPEG_QUALITY, 95])
        raw_u16 = simulate_bayer_from_rgb(
            bgr_ref,
            bayer_pattern="RGGB",
            bit_depth=12,
            black_level=64.0,
            seed=42,
        )
        cv2.imwrite(str(samples_dir / raw_name), raw_u16)
        (samples_dir / meta_name).write_text(
            json.dumps(
                {
                    "bayer_pattern": "RGGB",
                    "bit_depth": 12,
                    "black_level": 64.0,
                    "reference_jpeg": ref_name,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        created.append(raw_name)
    return created


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "samples"
    files = build_samples(root)
    for f in files:
        print(f"Generated 12-bit simulated Bayer sample: {f}")
