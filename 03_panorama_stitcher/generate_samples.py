"""Generate deterministic 4-shot Giza skyline panorama sets (ordered + scrambled)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _draw_palm_tree(
    canvas: np.ndarray, bx: int, by: int, height: int, rng: np.random.Generator
) -> None:
    """Draw a unique textured palm tree with randomized curved fronds."""
    lean = int(rng.integers(-26, 28))
    top_x, top_y = bx + lean, by - height
    pts = np.array(
        [[bx - 10, by], [bx + 10, by], [top_x + 5, top_y], [top_x - 5, top_y]],
        np.int32,
    )
    trunk_col = (int(rng.integers(38, 56)), int(rng.integers(56, 74)), int(rng.integers(82, 108)))
    cv2.fillPoly(canvas, [pts], trunk_col)
    for seg in range(10, height, int(rng.integers(11, 17))):
        frac = seg / float(height)
        lx = int(bx + frac * lean)
        ly = by - seg
        cv2.line(canvas, (lx - 7, ly), (lx + 7, ly), (28, 40, 62), 2)

    n_fronds = int(rng.integers(7, 11))
    base_angles = np.linspace(-170, 10, n_fronds) + rng.normal(0, 7, size=n_fronds)
    for angle_deg in base_angles:
        rad = np.deg2rad(float(angle_deg))
        length = float(rng.uniform(65, 105))
        ex = int(top_x + np.cos(rad) * length)
        ey = int(top_y + np.sin(rad) * (length * 0.65) + rng.uniform(10, 26))
        mx = int((top_x + ex) * 0.5)
        my = int((top_y + ey) * 0.5 - rng.uniform(8, 22))
        poly = np.array([[top_x, top_y], [mx, my], [ex, ey]], np.int32)
        leaf_col = (int(rng.integers(28, 52)), int(rng.integers(100, 138)), int(rng.integers(34, 62)))
        cv2.polylines(canvas, [poly], False, leaf_col, 4, cv2.LINE_AA)
        for k in range(1, 7):
            t = k / 7.0
            fx = int((1 - t) * top_x + t * ex)
            fy = int((1 - t) * top_y + t * ey)
            cv2.line(canvas, (fx, fy), (fx + int(rng.integers(-5, 8)), fy + int(rng.integers(10, 22))), (30, 92, 38), 2, cv2.LINE_AA)


def _draw_minaret(
    canvas: np.ndarray, cx: int, base_y: int, w: int, h: int, tint: tuple[int, int, int], windows: int
) -> None:
    """Draw a distinct mosque dome and minaret tower."""
    cv2.rectangle(canvas, (cx - w // 2, base_y - h), (cx + w // 2, base_y), tint, -1)
    cv2.rectangle(canvas, (cx - w // 2, base_y - h), (cx + w // 2, base_y), (78, 92, 108), 2)
    by = base_y - h
    cv2.rectangle(canvas, (cx - w // 2 - 8, by - 14), (cx + w // 2 + 8, by), (102, 118, 136), -1)
    cv2.ellipse(canvas, (cx, by - 14), (w // 2, 26), 0, 180, 360, (182, 198, 212), -1, cv2.LINE_AA)
    cv2.line(canvas, (cx, by - 40), (cx, by - 64), (65, 76, 90), 2)
    step = max(24, (h - 40) // max(windows, 1))
    for wy in range(by + 20, base_y - 24, step):
        cv2.rectangle(canvas, (cx - 6, wy), (cx + 6, wy + 16), (44, 52, 64), -1)


def _render_giza_master(w: int = 2600, h: int = 700) -> np.ndarray:
    """Render a wide, high-texture 2600x700 Giza skyline with unique regional landmarks."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Sky gradient + wispy clouds
    t_sky = np.clip(yy / (0.64 * h), 0.0, 1.0)
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    canvas[:, :, 0] = 228 - 45 * t_sky
    canvas[:, :, 1] = 172 + 42 * t_sky
    canvas[:, :, 2] = 112 + 108 * t_sky

    for cx, cy, rx, ry in [
        (320, 120, 130, 34),
        (780, 95, 165, 38),
        (1320, 135, 150, 32),
        (1920, 105, 175, 40),
        (2350, 145, 125, 30),
    ]:
        cloud = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        for c in range(3):
            canvas[:, :, c] += cloud * 38.0

    # Desert horizon & dunes
    horizon = 440.0 + 18.0 * np.sin(xx / 230.0) + 7.0 * np.cos(xx / 82.0)
    sand_mask = yy >= horizon
    sand_noise = rng.normal(0.0, 7.0, size=(h, w)).astype(np.float32)
    canvas[:, :, 0][sand_mask] = 98.0 + sand_noise[sand_mask]
    canvas[:, :, 1][sand_mask] = 166.0 + sand_noise[sand_mask]
    canvas[:, :, 2][sand_mask] = 212.0 + sand_noise[sand_mask]

    img = np.clip(canvas, 0, 255).astype(np.uint8)

    # Unique desert boulders/bushes across the midground
    for _ in range(36):
        bx = int(rng.integers(50, w - 50))
        by = int(rng.integers(455, 515))
        rx_b = int(rng.integers(10, 28))
        ry_b = int(rng.integers(5, 13))
        col_b = (int(rng.integers(50, 95)), int(rng.integers(85, 135)), int(rng.integers(105, 165)))
        cv2.ellipse(img, (bx, by), (rx_b, ry_b), int(rng.integers(-20, 20)), 0, 360, col_b, -1, cv2.LINE_AA)

    # Three distinct pyramids across the skyline
    pyramids = [
        ((640, 145), (340, 455), (860, 460), (925, 435), (122, 185, 226), (76, 122, 156)),
        ((1260, 110), (910, 460), (1515, 462), (1590, 430), (112, 174, 218), (64, 108, 144)),
        ((1830, 205), (1600, 460), (2005, 462), (2055, 442), (128, 190, 232), (82, 128, 162)),
    ]
    for apex, bl, br_mid, br_far, c_lit, c_shad in pyramids:
        cv2.fillPoly(img, [np.array([apex, bl, br_mid], np.int32)], c_lit)
        cv2.fillPoly(img, [np.array([apex, br_mid, br_far], np.int32)], c_shad)
        ay, by = apex[1], br_mid[1]
        for y_line in range(ay + 18, by, 15):
            frac = (y_line - ay) / float(max(by - ay, 1))
            xl = int(apex[0] + frac * (bl[0] - apex[0]))
            xm = int(apex[0] + frac * (br_mid[0] - apex[0]))
            xr = int(apex[0] + frac * (br_far[0] - apex[0]))
            cv2.line(img, (xl, y_line), (xm, y_line), (92, 148, 188), 1)
            cv2.line(img, (xm, y_line), (xr, y_line), (52, 88, 118), 1)

    # Distinct regional landmarks: left obelisk & minaret, middle archway ruin, right twin minarets
    cv2.fillPoly(img, [np.array([[360, 240], [346, 454], [382, 454], [370, 240], [365, 215]], np.int32)], (125, 150, 178))
    _draw_minaret(img, 200, 452, 56, 215, (148, 168, 184), 4)
    cv2.rectangle(img, (1010, 355), (1120, 458), (118, 142, 168), -1)
    cv2.ellipse(img, (1065, 415), (28, 42), 0, 180, 360, (62, 74, 92), -1)
    cv2.rectangle(img, (1037, 415), (1093, 458), (62, 74, 92), -1)
    _draw_minaret(img, 2245, 454, 60, 230, (135, 156, 176), 5)
    _draw_minaret(img, 2425, 456, 46, 165, (156, 174, 190), 3)

    # Unique randomized palm trees
    for bx, by, ph in [(125, 515, 165), (465, 505, 155), (905, 502, 145), (1545, 504, 160), (2120, 510, 175), (2515, 518, 145)]:
        _draw_palm_tree(img, bx, by, ph, rng)

    # Non-repeating textured stone wall along bottom (varying brick widths, colors, and decorative plaques)
    wall_y = 525
    cv2.rectangle(img, (0, wall_y), (w, h), (95, 118, 142), -1)
    y0 = wall_y
    row_i = 0
    while y0 < h:
        bh = int(rng.integers(28, 42))
        x0 = -int(rng.integers(0, 45))
        while x0 < w:
            bw = int(rng.integers(54, 112))
            shade = int(rng.integers(-22, 24))
            brick_col = (
                int(np.clip(95 + shade, 45, 165)),
                int(np.clip(118 + shade, 55, 185)),
                int(np.clip(142 + shade, 65, 205)),
            )
            x1 = min(w, x0 + bw)
            y1 = min(h, y0 + bh)
            cv2.rectangle(img, (x0, y0), (x1, y1), brick_col, -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (52, 64, 80), 2)
            x0 += bw
        y0 += bh
        row_i += 1

    # Distinct painted signs/plaques along the wall so every overlap zone is unmistakable
    plaques = [(480, 585, "WEST GATE"), (1160, 600, "GIZA PLATEAU"), (1740, 590, "EAST COURT"), (2250, 605, "CAMPUS")]
    for px, py, txt in plaques:
        cv2.rectangle(img, (px - 12, py - 26), (px + 175, py + 12), (42, 52, 68), -1)
        cv2.rectangle(img, (px - 12, py - 26), (px + 175, py + 12), (195, 210, 225), 2)
        cv2.putText(img, txt, (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 245), 2, cv2.LINE_AA)

    return img


def _extract_perspective_shots(master: np.ndarray) -> list[np.ndarray]:
    """Sample 4 overlapping ~880x620 camera views (~45% overlap) with slight exposure variation."""
    mh, mw = master.shape[:2]
    view_w, view_h = 880, 620
    # X start positions yielding ~45% overlap across 2600px wide skyline
    x_starts = [40, 550, 1080, 1620]
    y_top = (mh - view_h) // 2
    tilts = [-14, -5, 6, 15]
    exposure_scales = [0.94, 1.04, 0.96, 1.06]

    shots: list[np.ndarray] = []
    dst = np.array(
        [[0, 0], [view_w - 1, 0], [view_w - 1, view_h - 1], [0, view_h - 1]],
        dtype=np.float32,
    )
    for x0, tilt, exp_gain in zip(x_starts, tilts, exposure_scales):
        src = np.array(
            [
                [x0, y_top + max(0, tilt)],
                [x0 + view_w, y_top + max(0, -tilt)],
                [x0 + view_w, y_top + view_h - max(0, -tilt)],
                [x0, y_top + view_h - max(0, tilt)],
            ],
            dtype=np.float32,
        )
        H = cv2.getPerspectiveTransform(src, dst)
        shot = cv2.warpPerspective(master, H, (view_w, view_h), flags=cv2.INTER_CUBIC)
        shot = np.clip(shot.astype(np.float32) * exp_gain, 0, 255).astype(np.uint8)
        shots.append(shot)
    return shots


def build_samples(samples_dir: Path) -> None:
    samples_dir.mkdir(parents=True, exist_ok=True)
    master = _render_giza_master()
    shots = _extract_perspective_shots(master)

    # Set 1: Ordered 4-frame Giza skyline
    s1 = samples_dir / "sample_01_giza_skyline"
    s1.mkdir(parents=True, exist_ok=True)
    for idx, shot in enumerate(shots, start=1):
        cv2.imwrite(str(s1 / f"frame_{idx:02d}.png"), shot)

    # Set 2: Scrambled filenames to verify automatic pairwise-order detection
    s2 = samples_dir / "sample_02_scrambled"
    s2.mkdir(parents=True, exist_ok=True)
    mapping = {
        "shot_A.png": shots[2],  # 3rd left-to-right
        "shot_B.png": shots[0],  # 1st left-to-right
        "shot_C.png": shots[3],  # 4th left-to-right
        "shot_D.png": shots[1],  # 2nd left-to-right
    }
    for fname, shot in mapping.items():
        cv2.imwrite(str(s2 / fname), shot)

    (s2 / "ground_truth.json").write_text(
        json.dumps(
            {"expected_order": ["shot_B.png", "shot_D.png", "shot_A.png", "shot_C.png"]},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "samples"
    build_samples(root)
    print("Generated sample_01_giza_skyline and sample_02_scrambled.")
