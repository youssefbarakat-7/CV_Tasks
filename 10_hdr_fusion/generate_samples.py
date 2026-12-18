"""Generate synthetic harsh-desert HDR exposure brackets (including motion ghost test)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _build_desert_arch_radiance(
    w: int = 960, h: int = 640, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Create a true linear float32 HDR radiance map of a shaded courtyard arch overlooking desert sun.

    Exterior desert/sky sits at high radiance (12..55); shaded interior stone wall sits at 0.04..0.28.
    Returns (radiance_bgr, arch_opening_mask).
    """
    rng = rng or np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # 1. Blazing exterior sky + sun + desert dunes + pyramids
    sky_t = np.clip(yy / (0.62 * h), 0.0, 1.0)
    ext = np.zeros((h, w, 3), dtype=np.float32)
    ext[:, :, 0] = 28.0 - 10.0 * sky_t  # B
    ext[:, :, 1] = 22.0 + 4.0 * sky_t   # G
    ext[:, :, 2] = 16.0 + 10.0 * sky_t  # R

    sun_d = np.sqrt((xx - 405.0) ** 2 + (yy - 165.0) ** 2)
    sun_glow = 42.0 * np.exp(-(sun_d ** 2) / (2.0 * 48.0 ** 2))
    ext[:, :, 0] += sun_glow * 0.75
    ext[:, :, 1] += sun_glow * 0.95
    ext[:, :, 2] += sun_glow * 1.15

    # Sunlit desert dunes below y=390
    horizon = 385.0 + 10.0 * np.sin(xx / 110.0)
    sand = yy >= horizon
    ext[:, :, 0][sand] = 7.5
    ext[:, :, 1][sand] = 14.5
    ext[:, :, 2][sand] = 22.0

    # Two distant sunlit pyramids visible through the arch
    pyramids = [
        ([(480, 215), (345, 390), (575, 392)], (10.5, 17.5, 25.0)),
        ([(480, 215), (575, 392), (610, 380)], (5.0, 8.8, 13.0)),
        ([(635, 260), (545, 392), (710, 394)], (9.5, 16.0, 23.0)),
        ([(635, 260), (710, 394), (735, 384)], (4.5, 8.0, 12.0)),
    ]
    for pts, col in pyramids:
        cv2.fillPoly(ext, [np.array(pts, np.int32)], col)

    # 2. Deeply shaded interior courtyard arch wall (low radiance 0.04..0.28)
    interior = np.zeros((h, w, 3), dtype=np.float32)
    brick_h, brick_w = 40, 84
    row_idx = (yy // brick_h).astype(np.int32)
    x_shift = xx + (row_idx % 2) * (brick_w * 0.5)
    mortar = ((yy % brick_h) < 3.0) | ((x_shift % brick_w) < 3.0)
    stone_tex = 1.0 + rng.normal(0.0, 0.08, size=(h, w)).astype(np.float32)

    interior[:, :, 0] = 0.055 * stone_tex
    interior[:, :, 1] = 0.082 * stone_tex
    interior[:, :, 2] = 0.115 * stone_tex
    interior[mortar] *= 0.58

    # Soft bounce light on inner arch floor & warm wall lantern on left
    floor_mask = yy >= 460
    interior[floor_mask] *= 1.45
    lantern_d = np.sqrt((xx - 135.0) ** 2 + (yy - 255.0) ** 2)
    lantern_glow = 0.65 * np.exp(-(lantern_d ** 2) / (2.0 * 75.0 ** 2))
    interior[:, :, 0] += lantern_glow * 0.25
    interior[:, :, 1] += lantern_glow * 0.55
    interior[:, :, 2] += lantern_glow * 1.05
    # Lantern core
    cv2.rectangle(interior, (124, 240), (146, 272), (0.8, 1.8, 3.2), -1)

    # Arch opening mask (center-right doorway)
    arch_cx = 525
    arch_rx, arch_ry = 205, 195
    arch_cy = 285
    opening = ((xx >= arch_cx - arch_rx) & (xx <= arch_cx + arch_rx) & (yy >= arch_cy) & (yy <= 520)) | (
        (((xx - arch_cx) / arch_rx) ** 2 + ((yy - arch_cy) / arch_ry) ** 2) <= 1.0
    )

    radiance = interior.copy()
    radiance[opening] = ext[opening]
    return np.maximum(radiance, 0.0).astype(np.float32), opening


def _add_moving_person(
    radiance: np.ndarray, cx: int, cy: int = 445
) -> np.ndarray:
    """Stamp a vivid moving pedestrian silhouette onto the HDR radiance map."""
    out = radiance.copy()
    # Bright cyan-jacket pedestrian inside the shaded courtyard floor
    cv2.circle(out, (cx, cy - 58), 16, (0.35, 0.28, 0.24), -1, cv2.LINE_AA)
    cv2.rectangle(out, (cx - 22, cy - 40), (cx + 22, cy + 20), (1.35, 0.95, 0.18), -1)
    cv2.rectangle(out, (cx - 18, cy + 20), (cx - 4, cy + 68), (0.28, 0.20, 0.16), -1)
    cv2.rectangle(out, (cx + 4, cy + 20), (cx + 18, cy + 68), (0.28, 0.20, 0.16), -1)
    return out


def _render_exposure(
    radiance: np.ndarray, exposure_s: float, gamma: float = 2.2, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Simulate camera exposure from HDR radiance with realistic shot/read noise and clipping."""
    rng = rng or np.random.default_rng(42)
    lin = np.clip(radiance * exposure_s, 0.0, 1.0)
    noise = rng.normal(0.0, 0.004, size=lin.shape).astype(np.float32)
    srgb = np.power(np.clip(lin + noise, 0.0, 1.0), 1.0 / gamma)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def build_samples(samples_dir: Path) -> None:
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    base_radiance, _ = _build_desert_arch_radiance(rng=rng)
    exposures = [0.03125, 0.125, 0.5, 2.0, 8.0]

    # Bracket 1: static harsh desert arch
    b1_dir = samples_dir / "sample_01_desert_arch"
    b1_dir.mkdir(parents=True, exist_ok=True)
    meta1 = []
    for idx, t_s in enumerate(exposures):
        fname = f"frame_{idx:02d}_{t_s:.5g}s.png"
        frame = _render_exposure(base_radiance, t_s, rng=rng)
        cv2.imwrite(str(b1_dir / fname), frame)
        meta1.append({"file": fname, "exposure_s": t_s})
    (b1_dir / "exposures.json").write_text(json.dumps(meta1, indent=2), encoding="utf-8")

    # Bracket 2: moving pedestrian across the 5 exposures (ghost removal test)
    b2_dir = samples_dir / "sample_02_desert_motion"
    b2_dir.mkdir(parents=True, exist_ok=True)
    meta2 = []
    x_positions = [210, 325, 445, 565, 685]
    for idx, (t_s, cx) in enumerate(zip(exposures, x_positions)):
        fname = f"frame_{idx:02d}_{t_s:.5g}s.png"
        rad_t = _add_moving_person(base_radiance, cx=cx)
        frame = _render_exposure(rad_t, t_s, rng=rng)
        cv2.imwrite(str(b2_dir / fname), frame)
        meta2.append({"file": fname, "exposure_s": t_s})
    (b2_dir / "exposures.json").write_text(json.dumps(meta2, indent=2), encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "samples"
    build_samples(root)
    print("Generated sample_01_desert_arch and sample_02_desert_motion brackets.")
