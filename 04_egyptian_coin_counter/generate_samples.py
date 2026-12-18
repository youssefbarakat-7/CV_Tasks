"""Generate deterministic synthetic overhead coin scenes for verification and demos."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from coin_counter import SPEC_BY_LABEL


def _create_textured_background(
    width: int, height: int, base_bgr: tuple[int, int, int], rng: np.random.Generator
) -> np.ndarray:
    """Create a plain paper/desk background with gentle illumination gradient and micro-grain."""
    yy, xx = np.mgrid[0:height, 0:width]
    grad = ((xx / float(width)) - 0.5) * 10.0 + ((yy / float(height)) - 0.5) * 8.0
    noise = rng.normal(0.0, 2.2, size=(height, width, 1))

    canvas = np.zeros((height, width, 3), dtype=np.float32)
    for c in range(3):
        canvas[:, :, c] = base_bgr[c] + grad
    canvas += noise
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _draw_reference_rect(
    canvas: np.ndarray,
    center: tuple[int, int],
    width_mm: float,
    height_mm: float,
    px_per_mm: float,
    fill_bgr: tuple[int, int, int],
    label: str,
) -> tuple[int, int, int, int]:
    """Draw a sharp, clean rectangular reference object and return its bounding box."""
    w_px = int(round(width_mm * px_per_mm))
    h_px = int(round(height_mm * px_per_mm))
    x0 = center[0] - w_px // 2
    y0 = center[1] - h_px // 2
    x1 = x0 + w_px
    y1 = y0 + h_px

    # Subtle drop shadow
    cv2.rectangle(canvas, (x0 + 4, y0 + 5), (x1 + 4, y1 + 5), (175, 175, 175), -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), fill_bgr, -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        label,
        (x0 + 12, y0 + h_px // 2 + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 235, 240),
        1,
        cv2.LINE_AA,
    )
    return (x0, y0, x1, y1)


def _draw_coin(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    diameter_mm: float,
    px_per_mm: float,
    denomination: str,
    rng: np.random.Generator,
) -> int:
    """Render a realistic metallic Egyptian coin onto canvas and return radius_px."""
    radius_px = int(round((diameter_mm * px_per_mm) / 2.0))
    h, w = canvas.shape[:2]
    pad = radius_px + 10
    x0, x1 = max(0, cx - pad), min(w, cx + pad + 1)
    y0, y1 = max(0, cy - pad), min(h, cy + pad + 1)

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dx = (xx - cx).astype(np.float32)
    dy = (yy - cy).astype(np.float32)
    dist = np.sqrt(dx * dx + dy * dy)

    patch = canvas[y0:y1, x0:x1].astype(np.float32)

    # Subtle directional drop shadow
    shadow_dist = np.sqrt((dx - 4.0) ** 2 + (dy - 5.0) ** 2)
    shadow_mask = (shadow_dist <= radius_px * 1.02) & (dist > radius_px)
    patch[shadow_mask] *= 0.78

    # Directional metallic sheen across coin surface
    sheen = (-dx - dy) / max(float(radius_px), 1.0) * 14.0
    grain = rng.normal(0.0, 2.5, size=patch.shape[:2]).astype(np.float32)

    # Distinct BGR metallic palettes (kept clearly separated in HSV saturation)
    brass_bgr = np.array([58.0, 178.0, 218.0], dtype=np.float32)   # high saturation gold/brass
    silver_bgr = np.array([196.0, 194.0, 192.0], dtype=np.float32) # low saturation silver/nickel

    coin_mask = dist <= radius_px
    if denomination == "1 EGP":
        core_mask = dist <= (0.56 * radius_px)
        ring_mask = coin_mask & (~core_mask)
        for c in range(3):
            channel = patch[:, :, c]
            channel[core_mask] = brass_bgr[c] + sheen[core_mask] + grain[core_mask]
            channel[ring_mask] = silver_bgr[c] + sheen[ring_mask] + grain[ring_mask]
    elif denomination == "50 PT":
        for c in range(3):
            channel = patch[:, :, c]
            channel[coin_mask] = brass_bgr[c] + sheen[coin_mask] + grain[coin_mask]
    else:  # 25 PT
        for c in range(3):
            channel = patch[:, :, c]
            channel[coin_mask] = silver_bgr[c] + sheen[coin_mask] + grain[coin_mask]

    # Subtle inner embossed border and crisp outer rim for Hough gradient strength
    rim_mask = (dist >= radius_px * 0.88) & (dist <= radius_px * 0.94)
    patch[rim_mask] *= 0.86
    outer_edge = (dist >= radius_px - 1.5) & (dist <= radius_px)
    patch[outer_edge] *= 0.65

    canvas[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)
    return radius_px


def _place_coins(
    width: int,
    height: int,
    px_per_mm: float,
    coin_specs: list[tuple[str, float]],
    ref_bbox: tuple[int, int, int, int],
    rng: np.random.Generator,
) -> list[tuple[int, int, str, float]]:
    """Sample non-overlapping coin positions avoiding margins, HUD area, and reference object."""
    rx0, ry0, rx1, ry1 = ref_bbox
    placed: list[tuple[int, int, str, float, int]] = []

    for denom, dia_mm in coin_specs:
        r_px = int(round((dia_mm * px_per_mm) / 2.0))
        margin = r_px + 22
        for _ in range(8000):
            cx = int(rng.integers(margin, width - margin))
            cy = int(rng.integers(margin, height - margin))

            # Avoid HUD area at top-left so HUD stays crisp over empty paper
            if cx < 420 and cy < 185:
                continue

            # Avoid reference rectangle with generous padding
            if (rx0 - r_px - 22) <= cx <= (rx1 + r_px + 22) and (
                ry0 - r_px - 22
            ) <= cy <= (ry1 + r_px + 22):
                continue

            # Avoid overlapping previously placed coins
            if any(
                np.hypot(cx - px, cy - py) < (r_px + pr + 26)
                for px, py, _, _, pr in placed
            ):
                continue

            placed.append((cx, cy, denom, dia_mm, r_px))
            break
        else:
            raise RuntimeError(f"Failed to place coin {denom} without overlap.")

    return [(cx, cy, denom, dia_mm) for cx, cy, denom, dia_mm, _ in placed]


def build_samples(samples_dir: Path) -> dict:
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    ground_truth: dict[str, dict] = {}

    scenarios = [
        {
            "filename": "sample_01_mixed_standard.png",
            "width": 1200,
            "height": 900,
            "px_per_mm": 10.0,
            "bg_bgr": (236, 238, 240),
            "ref_center": (290, 620),
            "ref_w_mm": 50.0,
            "ref_h_mm": 50.0,
            "ref_bgr": (38, 42, 48),
            "ref_label": "50x50 mm",
            "coins": [
                ("1 EGP", 25.0),
                ("1 EGP", 25.0),
                ("1 EGP", 25.0),
                ("50 PT", 23.0),
                ("50 PT", 23.0),
                ("25 PT", 21.0),
                ("25 PT", 21.0),
            ],
        },
        {
            "filename": "sample_02_card_scale.png",
            "width": 1280,
            "height": 960,
            "px_per_mm": 7.5,
            "bg_bgr": (228, 232, 235),
            "ref_center": (360, 710),
            "ref_w_mm": 85.6,
            "ref_h_mm": 53.98,
            "ref_bgr": (72, 45, 28),
            "ref_label": "85.6 mm Card",
            "coins": [
                ("1 EGP", 25.0),
                ("1 EGP", 25.0),
                ("50 PT", 23.0),
                ("50 PT", 23.0),
                ("50 PT", 23.0),
                ("50 PT", 23.0),
                ("25 PT", 21.0),
                ("25 PT", 21.0),
                ("25 PT", 21.0),
            ],
        },
        {
            "filename": "sample_03_color_tiebreak.png",
            "width": 1200,
            "height": 900,
            "px_per_mm": 10.0,
            "bg_bgr": (235, 237, 239),
            "ref_center": (290, 620),
            "ref_w_mm": 50.0,
            "ref_h_mm": 50.0,
            "ref_bgr": (35, 38, 44),
            "ref_label": "50x50 mm",
            "coins": [
                ("1 EGP", 25.0),
                ("1 EGP", 23.8),  # Intentionally jittered into ambiguous zone near 50 PT
                ("50 PT", 23.0),
                ("50 PT", 23.0),
                ("25 PT", 22.2),  # Intentionally jittered into ambiguous zone near 50 PT
                ("25 PT", 21.0),
            ],
        },
    ]

    for sc in scenarios:
        canvas = _create_textured_background(
            sc["width"], sc["height"], sc["bg_bgr"], rng
        )
        ref_bbox = _draw_reference_rect(
            canvas,
            center=sc["ref_center"],
            width_mm=sc["ref_w_mm"],
            height_mm=sc["ref_h_mm"],
            px_per_mm=sc["px_per_mm"],
            fill_bgr=sc["ref_bgr"],
            label=sc["ref_label"],
        )
        placements = _place_coins(
            sc["width"],
            sc["height"],
            sc["px_per_mm"],
            sc["coins"],
            ref_bbox,
            rng,
        )

        counts = {"1 EGP": 0, "50 PT": 0, "25 PT": 0}
        coin_gt = []
        for cx, cy, denom, dia_mm in placements:
            r_px = _draw_coin(
                canvas, cx, cy, dia_mm, sc["px_per_mm"], denom, rng
            )
            counts[denom] += 1
            coin_gt.append(
                {
                    "x": cx,
                    "y": cy,
                    "radius_px": r_px,
                    "diameter_mm": dia_mm,
                    "label": denom,
                }
            )

        out_path = samples_dir / sc["filename"]
        cv2.imwrite(str(out_path), canvas)

        total_egp = sum(
            counts[label] * SPEC_BY_LABEL[label].value_egp for label in counts
        )
        ground_truth[sc["filename"]] = {
            "pixels_per_mm": sc["px_per_mm"],
            "ref_width_mm": sc["ref_w_mm"],
            "coin_count": len(placements),
            "counts": counts,
            "total_egp": round(total_egp, 2),
            "coins": coin_gt,
        }

    gt_path = samples_dir / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return ground_truth


if __name__ == "__main__":
    samples_root = Path(__file__).resolve().parent / "samples"
    gt = build_samples(samples_root)
    for name, info in gt.items():
        print(
            f"Generated {name}: {info['coin_count']} coins, "
            f"total={info['total_egp']:.2f} EGP, scale={info['pixels_per_mm']} px/mm"
        )
