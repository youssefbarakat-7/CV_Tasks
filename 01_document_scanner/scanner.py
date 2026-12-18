"""Core OpenCV pipeline for automatic document and ID card scanning."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


@dataclass
class ScanResult:
    """Result of scanning and rectifying one document or ID image."""

    image_path: Path
    corners: np.ndarray  # (4, 2) float32 in [TL, TR, BR, BL] order
    detection_method: str
    output_size: tuple[int, int]  # (width, height)
    scan_mode: str
    debug_stages: dict[str, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert scan metadata into a JSON-serializable dictionary."""
        return {
            "image": str(self.image_path),
            "detection_method": self.detection_method,
            "scan_mode": self.scan_mode,
            "output_width": int(self.output_size[0]),
            "output_height": int(self.output_size[1]),
            "corners": [
                [round(float(x), 2), round(float(y), 2)] for x, y in self.corners
            ],
        }


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) points deterministically into [TL, TR, BR, BL]."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = arr.sum(axis=1)
    d = np.diff(arr, axis=1).ravel()

    idx_tl = int(np.argmin(s))
    idx_br = int(np.argmax(s))
    idx_tr = int(np.argmin(d))
    idx_bl = int(np.argmax(d))

    if len({idx_tl, idx_tr, idx_br, idx_bl}) == 4:
        return np.array(
            [arr[idx_tl], arr[idx_tr], arr[idx_br], arr[idx_bl]], dtype=np.float32
        )

    # Fallback for degenerate/45-degree-rotated ties: sort clockwise around centroid
    center = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - center[1], arr[:, 0] - center[0])
    cw_order = np.argsort(angles)
    ordered = arr[cw_order]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def _is_valid_quad(
    pts: np.ndarray,
    img_w: int,
    img_h: int,
    min_area_ratio: float = 0.10,
) -> bool:
    """Validate convexity, image bounds, area ratio, and interior corner angles."""
    ordered = order_corners(pts)

    margin_x = 0.10 * img_w
    margin_y = 0.10 * img_h
    if np.any(ordered[:, 0] < -margin_x) or np.any(ordered[:, 0] > img_w + margin_x):
        return False
    if np.any(ordered[:, 1] < -margin_y) or np.any(ordered[:, 1] > img_h + margin_y):
        return False

    if not cv2.isContourConvex(ordered):
        return False

    area = float(cv2.contourArea(ordered))
    if area < min_area_ratio * float(img_w * img_h):
        return False

    # Verify all 4 interior angles lie within [35, 145] degrees
    for i in range(4):
        p_prev = ordered[(i - 1) % 4]
        p_curr = ordered[i]
        p_next = ordered[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-3 or n2 < 1e-3:
            return False
        cos_ang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        deg = float(np.degrees(np.arccos(cos_ang)))
        if deg < 35.0 or deg > 145.0:
            return False

    return True


def _preprocess_page_gray(work_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Suppress interior document text and compute a color-aware page edge map."""
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, close_k)
    blurred = cv2.GaussianBlur(closed, (5, 5), 1.0)

    med = float(np.median(blurred))
    low = max(15, int(0.50 * med))
    high = min(240, max(60, int(1.33 * med)))
    edges = cv2.Canny(blurred, low, high)

    # Also capture color-only borders (e.g. dark navy ID header on dark gray desk)
    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
    for ch_idx in (1, 2):
        ch = cv2.GaussianBlur(lab[:, :, ch_idx], (5, 5), 1.0)
        ch_edges = cv2.Canny(ch, 20, 60)
        edges = cv2.bitwise_or(edges, ch_edges)

    edge_close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, edge_close_k)
    return blurred, edges_closed


def _foreground_lab_mask(work_bgr: np.ndarray) -> np.ndarray:
    """Segment foreground document/card by LAB color distance from image border."""
    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    border = np.concatenate(
        [lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]], axis=0
    )
    bg_lab = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg_lab, axis=2)
    dist_u8 = np.clip(dist * 2.0, 0, 255).astype(np.uint8)
    dist_blur = cv2.GaussianBlur(dist_u8, (5, 5), 1.0)
    _, mask = cv2.threshold(dist_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)


def _detect_corners_contour(
    work_bgr: np.ndarray,
) -> tuple[Optional[np.ndarray], np.ndarray]:
    """Detect 4 document corners from color-aware edges, LAB foreground, and Otsu contours."""
    h, w = work_bgr.shape[:2]
    img_area = float(h * w)
    blurred, edges_closed = _preprocess_page_gray(work_bgr)
    lab_fg = _foreground_lab_mask(work_bgr)

    _, otsu_bin = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_inv = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    morph_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    otsu_bin = cv2.morphologyEx(otsu_bin, cv2.MORPH_OPEN, morph_k)
    otsu_inv = cv2.morphologyEx(otsu_inv, cv2.MORPH_OPEN, morph_k)

    best_score = -1.0
    best_quad: Optional[np.ndarray] = None

    for mask in (lab_fg, edges_closed, otsu_bin, otsu_inv):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.10 * img_area or area > 0.96 * img_area:
                continue

            peri = cv2.arcLength(cnt, True)
            if peri <= 0:
                continue

            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            solidity = area / max(hull_area, 1.0)

            for eps in (0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and _is_valid_quad(approx, w, h):
                    ordered = order_corners(approx)
                    quad_area = float(cv2.contourArea(ordered))
                    fit = min(area, quad_area) / max(area, quad_area, 1.0)
                    border_hits = int(
                        np.sum(
                            (ordered[:, 0] <= 2)
                            | (ordered[:, 0] >= w - 3)
                            | (ordered[:, 1] <= 2)
                            | (ordered[:, 1] >= h - 3)
                        )
                    )
                    if border_hits >= 3:
                        border_penalty = 0.15
                    elif border_hits == 2:
                        border_penalty = 0.65
                    else:
                        border_penalty = 1.0
                    eps_weight = 1.0 - 4.0 * eps
                    mask_weight = 1.15 if mask is edges_closed else 1.0
                    score = (
                        area
                        * solidity
                        * fit
                        * eps_weight
                        * border_penalty
                        * mask_weight
                    )
                    if score > best_score:
                        best_score = score
                        best_quad = ordered
                    break

    return best_quad, edges_closed


def _angle_diff_pi(a: float, b: float) -> float:
    """Shortest angular distance modulo pi."""
    d = abs((a - b) % np.pi)
    return min(d, float(np.pi) - d)


def _align_line_to_ref(rho: float, theta: float, theta_ref: float) -> tuple[float, float]:
    """Align (rho, theta) so theta stays within pi/2 of theta_ref with consistent rho sign."""
    diff = theta - theta_ref
    if diff > np.pi / 2.0:
        return -rho, theta - float(np.pi)
    if diff < -np.pi / 2.0:
        return -rho, theta + float(np.pi)
    return rho, theta


def _pick_extreme_boundary_lines(
    lines_rt: list[tuple[float, float]],
    theta_ref: float,
    min_sep_px: float,
) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
    """Pick the two outermost boundary lines (min-rho and max-rho clusters) in a family."""
    if len(lines_rt) < 2:
        return None

    aligned = [_align_line_to_ref(r, t, theta_ref) for r, t in lines_rt]
    rhos = [r for r, _ in aligned]
    min_rho = min(rhos)
    max_rho = max(rhos)
    if (max_rho - min_rho) < min_sep_px:
        return None

    band = max(14.0, 0.04 * (max_rho - min_rho))
    # Preserve original Hough vote order when picking representative inside each extreme band
    low_line = next((r, t) for r, t in aligned if r <= min_rho + band)
    high_line = next((r, t) for r, t in aligned if r >= max_rho - band)
    return low_line, high_line


def _intersect_lines(
    line_a: tuple[float, float], line_b: tuple[float, float]
) -> Optional[tuple[float, float]]:
    """Solve intersection of two Hesse normal form lines (rho, theta)."""
    rho1, theta1 = line_a
    rho2, theta2 = line_b
    mat = np.array(
        [[np.cos(theta1), np.sin(theta1)], [np.cos(theta2), np.sin(theta2)]],
        dtype=np.float64,
    )
    if abs(float(np.linalg.det(mat))) < 1e-4:
        return None
    rhs = np.array([rho1, rho2], dtype=np.float64)
    x, y = np.linalg.solve(mat, rhs)
    return float(x), float(y)


def _detect_corners_hough(
    work_bgr: np.ndarray,
) -> tuple[Optional[np.ndarray], np.ndarray]:
    """Detect 4 document corners via pairwise intersection of Hough page-border lines."""
    h, w = work_bgr.shape[:2]
    min_dim = float(min(h, w))
    _, edges_closed = _preprocess_page_gray(work_bgr)

    raw_lines = None
    for thresh in (120, 90, 70, 50, 35):
        candidate = cv2.HoughLines(edges_closed, 1.0, np.pi / 180.0, thresh)
        if candidate is not None and len(candidate) >= 4:
            raw_lines = candidate[:45, 0, :]
            break

    if raw_lines is None:
        return None, edges_closed

    lines_list = [(float(r), float(t)) for r, t in raw_lines]
    tol_rad = np.deg2rad(25.0)
    min_sep = 0.20 * min_dim

    # Try top distinct reference orientations in case the single strongest line is a shadow edge
    tried_refs: list[float] = []
    for _, theta_seed in lines_list[:10]:
        if any(_angle_diff_pi(theta_seed, tr) < np.deg2rad(10.0) for tr in tried_refs):
            continue
        tried_refs.append(theta_seed)

        fam_a = [
            (r, t) for r, t in lines_list if _angle_diff_pi(t, theta_seed) < tol_rad
        ]
        ortho_ref = (theta_seed + np.pi / 2.0) % np.pi
        fam_b = [
            (r, t) for r, t in lines_list if _angle_diff_pi(t, ortho_ref) < tol_rad
        ]

        pair_a = _pick_extreme_boundary_lines(fam_a, theta_seed, min_sep)
        pair_b = _pick_extreme_boundary_lines(fam_b, ortho_ref, min_sep)
        if pair_a is None or pair_b is None:
            continue

        corners_list: list[tuple[float, float]] = []
        for la in pair_a:
            for lb in pair_b:
                pt = _intersect_lines(la, lb)
                if pt is not None:
                    corners_list.append(pt)

        if len(corners_list) == 4:
            quad = np.array(corners_list, dtype=np.float32)
            if _is_valid_quad(quad, w, h):
                return order_corners(quad), edges_closed

    return None, edges_closed


def _fallback_min_area_rect(work_bgr: np.ndarray) -> np.ndarray:
    """Fallback bounding quad via minAreaRect on the largest foreground contour."""
    h, w = work_bgr.shape[:2]
    blurred, edges_closed = _preprocess_page_gray(work_bgr)
    _, otsu_bin = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for mask in (otsu_bin, edges_closed):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 0.08 * float(h * w):
                box = cv2.boxPoints(cv2.minAreaRect(largest))
                return order_corners(box)
    return np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
    )


def detect_document_corners(
    image: np.ndarray, method: str = "auto"
) -> tuple[np.ndarray, str, np.ndarray]:
    """Detect the 4 page corners in full-resolution coordinates.

    Returns (ordered_corners_4x2, used_method, edge_map_full_res).
    """
    h, w = image.shape[:2]
    max_dim = max(h, w)
    scale = 1000.0 / float(max_dim) if max_dim > 1000 else 1.0
    if scale < 1.0:
        work = cv2.resize(
            image,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = image.copy()

    quad: Optional[np.ndarray] = None
    used_method = method
    edges_work: np.ndarray

    if method == "contour":
        quad, edges_work = _detect_corners_contour(work)
        if quad is None:
            raise ValueError(
                "Contour corner detection failed to find a 4-corner document quad. "
                "Try --method hough or --method auto."
            )
    elif method == "hough":
        quad, edges_work = _detect_corners_hough(work)
        if quad is None:
            raise ValueError(
                "Hough-line intersection failed to locate 4 page borders. "
                "Try --method contour or --method auto."
            )
    elif method == "auto":
        quad, edges_work = _detect_corners_contour(work)
        if quad is not None:
            used_method = "contour"
        else:
            quad, edges_work = _detect_corners_hough(work)
            if quad is not None:
                used_method = "hough"
            else:
                quad = _fallback_min_area_rect(work)
                used_method = "minAreaRect-fallback"
    else:
        raise ValueError(f"Unsupported detection method: {method}")

    corners_full = order_corners(quad / scale)
    corners_full[:, 0] = np.clip(corners_full[:, 0], 0, w - 1)
    corners_full[:, 1] = np.clip(corners_full[:, 1], 0, h - 1)

    edges_full = (
        cv2.resize(edges_work, (w, h), interpolation=cv2.INTER_NEAREST)
        if scale < 1.0
        else edges_work
    )
    return corners_full, used_method, edges_full


def warp_document(
    image: np.ndarray,
    corners: np.ndarray,
    aspect_ratio: str = "auto",
    trim_px: int = 2,
) -> np.ndarray:
    """Apply perspective warp to rectify the document into a flat top-down view."""
    ordered = order_corners(corners)
    tl, tr, br, bl = ordered

    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))

    out_w = max(100, int(round(max(w_top, w_bot))))
    out_h = max(100, int(round(max(h_left, h_right))))

    if aspect_ratio == "a4":
        ratio = 1.4142
        if out_w > out_h:
            out_h = int(round(out_w / ratio))
        else:
            out_h = int(round(out_w * ratio))
    elif aspect_ratio == "id":
        ratio = 85.6 / 53.98
        if out_w >= out_h:
            out_h = int(round(out_w / ratio))
        else:
            out_w = int(round(out_h / ratio))

    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(image, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC)

    if trim_px > 0 and min(out_w, out_h) > (4 * trim_px + 20):
        warped = warped[trim_px : out_h - trim_px, trim_px : out_w - trim_px]

    return warped


def _normalize_illumination(channel: np.ndarray) -> np.ndarray:
    """Divide by smooth large-scale background estimate to remove cast shadows."""
    h, w = channel.shape[:2]
    k = max(51, (min(h, w) // 8) | 1)
    bg = cv2.GaussianBlur(channel.astype(np.float32), (k, k), 0)
    norm = (channel.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def enhance_scan(warped_bgr: np.ndarray, mode: str = "bw") -> np.ndarray:
    """Enhance rectified document appearance for 'bw', 'gray', or 'color' output."""
    if mode == "bw":
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
        norm = _normalize_illumination(gray)
        denoised = cv2.GaussianBlur(norm, (3, 3), 0.6)
        thresh = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=21,
            C=11,
        )
        return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    if mode == "gray":
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
        norm = _normalize_illumination(gray)
        lo, hi = np.percentile(norm, (1.0, 99.0))
        if hi > lo + 5.0:
            stretched = np.clip((norm.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255)
            norm = stretched.astype(np.uint8)
        return cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)

    if mode == "color":
        lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_chan)
        l_final = cv2.addWeighted(l_enh, 0.45, l_chan, 0.55, 0)
        merged = cv2.merge([l_final, a_chan, b_chan])
        bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.06, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    raise ValueError(f"Unsupported scan mode: {mode}")


def render_corners_overlay(
    image: np.ndarray,
    corners: np.ndarray,
    method: str,
    output_size: tuple[int, int],
) -> np.ndarray:
    """Draw detected 4-corner quad, corner tags, and summary badge onto input image."""
    canvas = image.copy()
    pts_int = np.int32(np.round(corners))
    cv2.polylines(canvas, [pts_int], True, (0, 225, 90), 3, cv2.LINE_AA)

    tags = ("TL", "TR", "BR", "BL")
    for tag, (cx, cy) in zip(tags, pts_int):
        cv2.circle(canvas, (int(cx), int(cy)), 9, (0, 185, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(cx), int(cy)), 9, (20, 20, 20), 2, cv2.LINE_AA)
        tx = max(8, min(canvas.shape[1] - 40, int(cx) + 12))
        ty = max(24, min(canvas.shape[0] - 10, int(cy) - 10))
        cv2.rectangle(canvas, (tx - 4, ty - 16), (tx + 28, ty + 5), (20, 22, 26), -1)
        cv2.putText(
            canvas,
            tag,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )

    badge_lines = [
        f"Method: {method}",
        f"Rectified: {output_size[0]} x {output_size[1]} px",
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.56
    pad = 10
    sizes = [cv2.getTextSize(line, font, scale, 1)[0] for line in badge_lines]
    bw = max(s[0] for s in sizes) + 2 * pad
    lh = max(s[1] for s in sizes)
    bh = len(badge_lines) * lh + 8 + 2 * pad

    overlay = canvas.copy()
    cv2.rectangle(overlay, (12, 12), (12 + bw, 12 + bh), (20, 22, 26), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0.0, canvas)
    cv2.rectangle(canvas, (12, 12), (12 + bw, 12 + bh), (0, 225, 90), 1, cv2.LINE_AA)

    y_pos = 12 + pad + lh
    for idx, line in enumerate(badge_lines):
        color = (0, 225, 90) if idx == 0 else (235, 238, 242)
        cv2.putText(canvas, line, (12 + pad, y_pos), font, scale, color, 1, cv2.LINE_AA)
        y_pos += lh + 8

    return canvas


def _letterbox_to_box(image: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize image preserving aspect ratio onto a dark neutral canvas."""
    h, w = image.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(
        image,
        (nw, nh),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )
    canvas = np.full((target_h, target_w, 3), (30, 32, 36), dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def render_debug_panel(result: ScanResult) -> np.ndarray:
    """Render a 2x2 debug grid with stacked titles above each stage."""
    overlay_img = result.debug_stages["overlay"]
    edges_bgr = cv2.cvtColor(result.debug_stages["edges"], cv2.COLOR_GRAY2BGR)
    warped_color = result.debug_stages["warped_color"]
    final_scan = result.debug_stages["scan"]

    panel_w, panel_h = 600, 450
    panels = [
        ("1. Input & Detected Corners", overlay_img),
        ("2. Page Edge Map", edges_bgr),
        ("3. Warped Color", warped_color),
        (f"4. Final Scan ({result.scan_mode})", final_scan),
    ]

    styled: list[np.ndarray] = []
    for title, img in panels:
        framed = _letterbox_to_box(img, panel_w, panel_h)
        header = np.full((34, panel_w, 3), (22, 24, 28), dtype=np.uint8)
        cv2.putText(
            header,
            title,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 242, 245),
            1,
            cv2.LINE_AA,
        )
        styled.append(np.vstack([header, framed]))

    top_row = np.hstack([styled[0], styled[1]])
    bot_row = np.hstack([styled[2], styled[3]])
    return np.vstack([top_row, bot_row])


def export_pdf(scan_images_bgr: list[np.ndarray], pdf_path: Path | str) -> Path:
    """Export one or more BGR scan images into a single multi-page PDF."""
    if not scan_images_bgr:
        raise ValueError("Cannot export PDF from an empty list of scans.")
    out_path = Path(pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pil_pages = [
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in scan_images_bgr
    ]
    first, rest = pil_pages[0], pil_pages[1:]
    first.save(
        str(out_path),
        "PDF",
        resolution=150.0,
        save_all=True,
        append_images=rest,
    )
    return out_path


def scan_image(
    image_path: Path | str,
    mode: str = "bw",
    method: str = "auto",
    aspect_ratio: str = "auto",
    trim_px: int = 2,
) -> ScanResult:
    """Run the full document/ID scanning pipeline on a single image."""
    path = Path(image_path)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")

    corners, used_method, edges_full = detect_document_corners(image, method=method)
    warped_color = warp_document(
        image, corners, aspect_ratio=aspect_ratio, trim_px=trim_px
    )
    scanned = enhance_scan(warped_color, mode=mode)
    out_h, out_w = scanned.shape[:2]
    overlay = render_corners_overlay(image, corners, used_method, (out_w, out_h))

    return ScanResult(
        image_path=path,
        corners=corners,
        detection_method=used_method,
        output_size=(out_w, out_h),
        scan_mode=mode,
        debug_stages={
            "input": image,
            "edges": edges_full,
            "overlay": overlay,
            "warped_color": warped_color,
            "scan": scanned,
        },
    )
