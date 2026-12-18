"""Generate deterministic perspective-distorted document & ID samples for testing."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _make_desk_background(
    width: int,
    height: int,
    base_bgr: tuple[int, int, int],
    rng: np.random.Generator,
    wood_grain: bool = False,
) -> np.ndarray:
    """Create a dark wooden or slate desk texture."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bg = np.zeros((height, width, 3), dtype=np.float32)
    for c in range(3):
        bg[:, :, c] = base_bgr[c]

    if wood_grain:
        streak = np.sin(yy * 0.08 + np.sin(xx * 0.012) * 3.0) * 6.0
        bg += streak[:, :, None]

    vignette = -((xx - width / 2.0) ** 2 + (yy - height / 2.0) ** 2) / (
        (width * 0.9) ** 2
    ) * 18.0
    noise = rng.normal(0.0, 2.5, size=(height, width, 1)).astype(np.float32)
    bg = bg + vignette[:, :, None] + noise
    return np.clip(bg, 0, 255).astype(np.uint8)


def _render_textbook_page(w: int = 720, h: int = 980) -> np.ndarray:
    """Render a clean textbook-style page with headings, text blocks, equation, and diagram."""
    page = np.full((h, w, 3), (246, 246, 244), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Header rule & title
    cv2.putText(page, "CSE381: COMPUTER VISION", (55, 72), font, 1.05, (28, 34, 48), 2, cv2.LINE_AA)
    cv2.putText(page, "Chapter 4 - Planar Homography & Rectification", (55, 114), font, 0.65, (60, 75, 105), 1, cv2.LINE_AA)
    cv2.line(page, (55, 134), (w - 55, 134), (70, 85, 115), 2)

    # Paragraph 1
    lines_p1 = [
        "A projective transformation maps points from one plane",
        "to another using a 3x3 homography matrix H with eight",
        "degrees of freedom. Given four non-collinear point",
        "correspondences (x_i, y_i) <-> (u_i, v_i), we solve",
        "for H via Direct Linear Transformation (DLT).",
    ]
    y = 185
    for line in lines_p1:
        cv2.putText(page, line, (55, y), font, 0.62, (32, 32, 36), 1, cv2.LINE_AA)
        y += 38

    # Highlighted equation box
    cv2.rectangle(page, (75, 395), (w - 75, 485), (232, 238, 246), -1)
    cv2.rectangle(page, (75, 395), (w - 75, 485), (120, 140, 175), 2)
    cv2.putText(page, "x' = H * x   where   det(H) != 0", (135, 450), font, 0.85, (22, 40, 82), 2, cv2.LINE_AA)

    # Section 2 + simple perspective diagram
    cv2.putText(page, "4.2 Document Dewarping Pipeline", (55, 545), font, 0.78, (28, 34, 48), 2, cv2.LINE_AA)
    lines_p2 = [
        "1. Suppress interior text using morphological closing.",
        "2. Detect page borders via Canny edges or Hough lines.",
        "3. Order corners [TL, TR, BR, BL] and warpPerspective.",
        "4. Normalize illumination and apply adaptive threshold.",
    ]
    y = 590
    for line in lines_p2:
        cv2.putText(page, line, (55, y), font, 0.58, (35, 35, 40), 1, cv2.LINE_AA)
        y += 36

    # Simple geometric illustration
    cv2.rectangle(page, (85, 755), (300, 915), (238, 242, 246), -1)
    cv2.rectangle(page, (85, 755), (300, 915), (80, 95, 120), 2)
    cv2.polylines(
        page,
        [np.array([[120, 790], [270, 775], [250, 895], [105, 880]], np.int32)],
        True,
        (30, 110, 190),
        2,
        cv2.LINE_AA,
    )
    cv2.arrowedLine(page, (325, 835), (415, 835), (40, 45, 55), 2, tipLength=0.2)
    cv2.rectangle(page, (440, 770), (630, 900), (252, 252, 252), -1)
    cv2.rectangle(page, (440, 770), (630, 900), (30, 140, 70), 2)
    cv2.putText(page, "Flat Scan", (482, 842), font, 0.65, (30, 120, 60), 2, cv2.LINE_AA)
    return page


def _render_id_card(w: int = 856, h: int = 540) -> np.ndarray:
    """Render a synthetic university ID card with 85.6 x 54 proportions."""
    card = np.full((h, w, 3), (242, 245, 249), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Top navy banner + gold accent bar
    cv2.rectangle(card, (0, 0), (w, 112), (96, 48, 22), -1)
    cv2.rectangle(card, (0, 112), (w, 124), (45, 175, 220), -1)
    cv2.putText(card, "MSA UNIVERSITY", (36, 54), font, 1.10, (250, 250, 252), 2, cv2.LINE_AA)
    cv2.putText(card, "FACULTY OF ENGINEERING - STUDENT ID", (36, 92), font, 0.58, (215, 228, 245), 1, cv2.LINE_AA)

    # Photo placeholder box
    cv2.rectangle(card, (42, 160), (242, 405), (205, 214, 225), -1)
    cv2.rectangle(card, (42, 160), (242, 405), (96, 48, 22), 2)
    cv2.circle(card, (142, 250), 42, (115, 128, 148), -1, cv2.LINE_AA)
    cv2.ellipse(card, (142, 385), (68, 52), 0, 180, 360, (115, 128, 148), -1, cv2.LINE_AA)

    # Student metadata fields
    fields = [
        ("NAME:", "AMR MOHAMED HASSAN", 195),
        ("DEPT:", "COMPUTER SYSTEMS ENG.", 250),
        ("ID NO:", "2023-CSE-38104", 305),
        ("VALID:", "2026 / 2027", 360),
    ]
    for label, val, y in fields:
        cv2.putText(card, label, (280, y), font, 0.62, (90, 95, 110), 1, cv2.LINE_AA)
        cv2.putText(card, val, (385, y), font, 0.72, (25, 28, 36), 2, cv2.LINE_AA)

    # Barcode strip at bottom
    rng = np.random.default_rng(7)
    bx = 42
    while bx < w - 50:
        bw = int(rng.choice([3, 5, 8, 11]))
        if rng.random() > 0.38:
            cv2.rectangle(card, (bx, 442), (bx + bw, 502), (24, 26, 30), -1)
        bx += bw + int(rng.choice([3, 5, 7]))
    return card


def _render_notes_page(w: int = 720, h: int = 960) -> np.ndarray:
    """Render a lecture notes page for the uneven-shadow test."""
    page = np.full((h, w, 3), (245, 245, 242), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "LECTURE 6: EDGE & LINE DETECTION", (50, 75), font, 0.92, (25, 30, 42), 2, cv2.LINE_AA)
    cv2.line(page, (50, 98), (w - 50, 98), (45, 55, 75), 2)

    notes = [
        "- Gaussian smoothing removes high-frequency noise.",
        "- Sobel gradients compute magnitude G and angle theta.",
        "- Non-maximum suppression thins edges to 1px width.",
        "- Hysteresis thresholding links weak & strong edges.",
        "- Hough transform votes in (rho, theta) space.",
        "- Adaptive thresholding handles uneven lighting.",
        "- Homography H rectifies perspective distortion.",
        "- Always verify corner order [TL, TR, BR, BL].",
    ]
    y = 165
    for idx, line in enumerate(notes):
        cv2.putText(page, line, (52, y), font, 0.62, (30, 32, 36), 1, cv2.LINE_AA)
        y += 62
        if idx == 3:
            cv2.line(page, (60, y - 22), (w - 60, y - 22), (185, 195, 210), 1)

    cv2.rectangle(page, (70, 710), (w - 70, 880), (235, 240, 245), -1)
    cv2.rectangle(page, (70, 710), (w - 70, 880), (60, 75, 100), 2)
    cv2.putText(page, "Key Takeaway: Illumination normalization", (98, 780), font, 0.68, (25, 45, 85), 2, cv2.LINE_AA)
    cv2.putText(page, "prevents half-page shadows from turning black.", (98, 830), font, 0.62, (35, 45, 65), 1, cv2.LINE_AA)
    return page


def _composite_perspective(
    bg: np.ndarray,
    doc: np.ndarray,
    dst_corners: np.ndarray,
    shadow_diagonal: bool = False,
) -> np.ndarray:
    """Warp doc onto bg at dst_corners with subtle drop shadow and optional diagonal cast shadow."""
    bh, bw = bg.shape[:2]
    dh, dw = doc.shape[:2]
    src = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], dtype=np.float32)
    dst = np.asarray(dst_corners, dtype=np.float32)

    H = cv2.getPerspectiveTransform(src, dst)
    warped_doc = cv2.warpPerspective(doc, H, (bw, bh), flags=cv2.INTER_CUBIC)
    mask = np.full((dh, dw), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(mask, H, (bw, bh), flags=cv2.INTER_LINEAR)

    # Drop shadow underneath document
    shadow_offset = np.float32([[10, 12]])
    H_shad = cv2.getPerspectiveTransform(src, dst + shadow_offset)
    shad_mask = cv2.warpPerspective(mask, H_shad, (bw, bh), flags=cv2.INTER_LINEAR)
    shad_blur = cv2.GaussianBlur(shad_mask, (25, 25), 8.0).astype(np.float32) / 255.0

    canvas = bg.astype(np.float32) * (1.0 - 0.35 * shad_blur[:, :, None])
    alpha = (warped_mask.astype(np.float32) / 255.0)[:, :, None]
    canvas = warped_doc.astype(np.float32) * alpha + canvas * (1.0 - alpha)

    if shadow_diagonal:
        yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        # Smooth shadow darkening the lower-right half of the frame/page by ~45%
        diag = (0.65 * (xx / bw) + 0.55 * (yy / bh)) - 0.58
        shadow_factor = 1.0 - 0.45 * (1.0 / (1.0 + np.exp(-diag * 16.0)))
        canvas *= shadow_factor[:, :, None]

    return np.clip(canvas, 0, 255).astype(np.uint8)


def build_samples(samples_dir: Path) -> dict:
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    ground_truth: dict[str, dict] = {}

    specs = [
        {
            "filename": "sample_01_textbook_page.png",
            "bg": _make_desk_background(1200, 900, (58, 44, 34), rng, wood_grain=True),
            "doc": _render_textbook_page(),
            "corners": [[295, 110], [835, 145], [945, 790], [205, 745]],
            "shadow": False,
        },
        {
            "filename": "sample_02_id_card.png",
            "bg": _make_desk_background(1200, 900, (48, 52, 58), rng, wood_grain=False),
            "doc": _render_id_card(),
            "corners": [[250, 240], [925, 165], [980, 625], [210, 695]],
            "shadow": False,
        },
        {
            "filename": "sample_03_shadow_document.png",
            "bg": _make_desk_background(1200, 900, (54, 48, 44), rng, wood_grain=True),
            "doc": _render_notes_page(),
            "corners": [[275, 130], [820, 95], [935, 775], [235, 815]],
            "shadow": True,
        },
    ]

    for sp in specs:
        composed = _composite_perspective(
            sp["bg"],
            sp["doc"],
            np.array(sp["corners"], dtype=np.float32),
            shadow_diagonal=sp["shadow"],
        )
        out_path = samples_dir / sp["filename"]
        cv2.imwrite(str(out_path), composed)
        ground_truth[sp["filename"]] = {
            "corners": sp["corners"],
            "shadow": sp["shadow"],
        }

    gt_path = samples_dir / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return ground_truth


if __name__ == "__main__":
    samples_root = Path(__file__).resolve().parent / "samples"
    gt = build_samples(samples_root)
    for name, info in gt.items():
        print(f"Generated {name}: corners={info['corners']}")
