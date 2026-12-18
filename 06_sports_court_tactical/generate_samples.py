"""Generate broadcast/stands-angle futsal and basketball court test scenes with ground truth."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from court_tactical import COURT_TEMPLATES, draw_court_template


def _draw_person_on_court(
    canvas: np.ndarray, fx: int, fy: int, kind: str, jersey_bgr: tuple[int, int, int]
) -> None:
    """Draw a clean player standing upward from foot point (fx, fy) or a ball at (fx, fy)."""
    if kind == "ball":
        cv2.circle(canvas, (fx + 3, fy + 3), 7, (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(canvas, (fx, fy), 7, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(canvas, (fx, fy), 7, (30, 30, 30), 1, cv2.LINE_AA)
        return

    # Foot shadow
    cv2.ellipse(canvas, (fx, fy), (11, 5), 0, 0, 360, (30, 30, 30), -1, cv2.LINE_AA)
    # Legs
    cv2.line(canvas, (fx - 4, fy), (fx - 3, fy - 18), (35, 38, 45), 4, cv2.LINE_AA)
    cv2.line(canvas, (fx + 4, fy), (fx + 3, fy - 18), (35, 38, 45), 4, cv2.LINE_AA)
    # Jersey torso
    cv2.rectangle(canvas, (fx - 9, fy - 38), (fx + 9, fy - 17), jersey_bgr, -1)
    cv2.rectangle(canvas, (fx - 9, fy - 38), (fx + 9, fy - 17), (240, 240, 240), 1)
    # Head
    cv2.circle(canvas, (fx, fy - 45), 6, (175, 200, 230), -1, cv2.LINE_AA)


def _render_scene(
    court_type: str,
    dst_corners: np.ndarray,
    entities_m: list[tuple[str, str, float, float, tuple[int, int, int]]],
    bg_bgr: tuple[int, int, int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict]]:
    """Project a court template into a 1280x720 stands-view photo and draw players/ball."""
    tpl = COURT_TEMPLATES[court_type]
    top_court = draw_court_template(court_type)

    # Outer dark arena floor background
    bw, bh = 1280, 720
    bg = np.full((bh, bw, 3), bg_bgr, dtype=np.float32)
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    bg += (((xx / bw) - 0.5) * 14.0 + ((yy / bh) - 0.5) * 10.0)[:, :, None]
    bg += rng.normal(0.0, 2.2, size=(bh, bw, 1)).astype(np.float32)
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)

    # Subtle stands/bleacher stripes near top of frame
    cv2.rectangle(bg_u8, (0, 0), (bw, 62), (34, 38, 46), -1)
    for sx in range(30, bw, 70):
        cv2.rectangle(bg_u8, (sx, 14), (sx + 40, 48), (48, 54, 64), -1)

    H = cv2.getPerspectiveTransform(tpl.corners_px, dst_corners.astype(np.float32))
    warped_court = cv2.warpPerspective(top_court, H, (bw, bh), flags=cv2.INTER_CUBIC)
    th, tw = top_court.shape[:2]
    src_mask = np.full((th, tw), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(src_mask, H, (bw, bh), flags=cv2.INTER_LINEAR)

    alpha = (warped_mask.astype(np.float32) / 255.0)[:, :, None]
    scene = np.clip(
        warped_court.astype(np.float32) * alpha + bg_u8.astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)

    # Map real-world court (x_m, y_m) -> tactical px -> broadcast pixel (fx, fy)
    meta_points: list[dict] = []
    for label, kind, xm, ym, jersey in entities_m:
        tx, ty = tpl.meters_to_px(xm, ym)
        pt_src = np.array([[[float(tx), float(ty)]]], dtype=np.float64)
        fx, fy = cv2.perspectiveTransform(pt_src, H)[0, 0]
        _draw_person_on_court(scene, int(round(fx)), int(round(fy)), kind, jersey)
        meta_points.append(
            {
                "label": label,
                "kind": kind,
                "x": round(float(fx), 1),
                "y": round(float(fy), 1),
                "gt_x_m": xm,
                "gt_y_m": ym,
            }
        )

    return scene, meta_points


def build_samples(samples_dir: Path) -> dict:
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    gt: dict[str, dict] = {}

    # 1. Futsal broadcast scene (40m x 20m)
    futsal_corners = np.array(
        [[255, 195], [1035, 195], [1190, 585], [100, 585]], dtype=np.float32
    )
    futsal_entities = [
        ("P1", "player", 10.5, 7.0, (40, 75, 225)),
        ("P2", "player", 18.0, 12.5, (40, 75, 225)),
        ("P3", "player", 27.5, 6.0, (225, 110, 40)),
        ("P4", "player", 33.0, 13.5, (225, 110, 40)),
        ("Ball", "ball", 21.5, 9.5, (245, 245, 245)),
    ]
    f_img, f_pts = _render_scene(
        "futsal", futsal_corners, futsal_entities, (38, 44, 52), rng
    )
    f_name = "sample_01_futsal_broadcast.png"
    cv2.imwrite(str(samples_dir / f_name), f_img)
    (samples_dir / "sample_01_futsal_broadcast.meta.json").write_text(
        json.dumps(
            {
                "court_type": "futsal",
                "points": [
                    {"label": p["label"], "kind": p["kind"], "x": p["x"], "y": p["y"]}
                    for p in f_pts
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    gt[f_name] = {"court_type": "futsal", "corners": futsal_corners.tolist(), "points": f_pts}

    # 2. Basketball stands-view angled scene (28m x 15m)
    bball_corners = np.array(
        [[295, 175], [1065, 220], [1155, 610], [125, 545]], dtype=np.float32
    )
    bball_entities = [
        ("P1", "player", 6.2, 4.5, (45, 60, 220)),
        ("P2", "player", 12.0, 10.2, (45, 60, 220)),
        ("P3", "player", 20.5, 7.5, (215, 95, 35)),
        ("P4", "player", 24.0, 11.0, (215, 95, 35)),
        ("Ball", "ball", 19.0, 7.2, (245, 245, 245)),
    ]
    b_img, b_pts = _render_scene(
        "basketball", bball_corners, bball_entities, (46, 42, 38), rng
    )
    b_name = "sample_02_basketball_stands.png"
    cv2.imwrite(str(samples_dir / b_name), b_img)
    (samples_dir / "sample_02_basketball_stands.meta.json").write_text(
        json.dumps(
            {
                "court_type": "basketball",
                "points": [
                    {"label": p["label"], "kind": p["kind"], "x": p["x"], "y": p["y"]}
                    for p in b_pts
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    gt[b_name] = {"court_type": "basketball", "corners": bball_corners.tolist(), "points": b_pts}

    (samples_dir / "ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")
    return gt


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "samples"
    gt = build_samples(root)
    print(f"Generated {len(gt)} sports court broadcast scenes with ground truth.")
