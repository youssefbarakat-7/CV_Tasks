"""Core OpenCV pipeline for Egyptian currency coin detection, sizing, and sorting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class CoinSpec:
    """Reference specification for an Egyptian coin denomination."""

    label: str
    diameter_mm: float
    value_egp: float
    appearance: str  # "bimetallic", "gold", or "silver"
    color_bgr: tuple[int, int, int]


EGYPTIAN_COINS: tuple[CoinSpec, ...] = (
    CoinSpec(
        label="1 EGP",
        diameter_mm=25.0,
        value_egp=1.00,
        appearance="bimetallic",
        color_bgr=(0, 195, 255),
    ),
    CoinSpec(
        label="50 PT",
        diameter_mm=23.0,
        value_egp=0.50,
        appearance="gold",
        color_bgr=(60, 200, 80),
    ),
    CoinSpec(
        label="25 PT",
        diameter_mm=21.0,
        value_egp=0.25,
        appearance="silver",
        color_bgr=(235, 160, 40),
    ),
)

UNKNOWN_SPEC = CoinSpec(
    label="Unknown",
    diameter_mm=0.0,
    value_egp=0.0,
    appearance="uncertain",
    color_bgr=(60, 60, 230),
)

SPEC_BY_LABEL: dict[str, CoinSpec] = {spec.label: spec for spec in EGYPTIAN_COINS}
SPEC_BY_LABEL[UNKNOWN_SPEC.label] = UNKNOWN_SPEC


@dataclass
class DetectedCoin:
    """Single detected coin with geometry, color metrics, and classification."""

    x: int
    y: int
    radius_px: int
    diameter_mm: float
    label: str
    value_egp: float
    color_class: str
    s_inner: float
    s_outer: float
    confidence_note: str = ""


@dataclass
class CountResult:
    """Full analysis result for one image."""

    image_path: Path
    ref_mode: str
    ref_width_mm: float
    pixels_per_mm: float
    use_color_check: bool
    coins: list[DetectedCoin] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    total_egp: float = 0.0
    ref_box: Optional[np.ndarray] = None
    debug_stages: dict[str, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert result into a JSON-serializable dictionary."""
        return {
            "image": str(self.image_path),
            "ref_mode": self.ref_mode,
            "ref_width_mm": round(self.ref_width_mm, 3),
            "pixels_per_mm": round(self.pixels_per_mm, 4),
            "use_color_check": self.use_color_check,
            "coin_count": len(self.coins),
            "counts": self.counts,
            "total_egp": round(self.total_egp, 2),
            "coins": [
                {
                    "x": c.x,
                    "y": c.y,
                    "radius_px": c.radius_px,
                    "diameter_mm": round(c.diameter_mm, 2),
                    "label": c.label,
                    "value_egp": round(c.value_egp, 2),
                    "color_class": c.color_class,
                    "s_inner": round(c.s_inner, 1),
                    "s_outer": round(c.s_outer, 1),
                }
                for c in self.coins
            ],
        }


def calibrate_from_rect(
    image: np.ndarray, ref_width_mm: float
) -> tuple[float, np.ndarray]:
    """Detect a known rectangular reference object and return (pixels_per_mm, box_points).

    Supports both dark-on-light and light-on-dark reference rectangles by inspecting
    Otsu binary masks as well as closed Canny edges.
    """
    if ref_width_mm <= 0:
        raise ValueError("ref_width_mm must be positive.")

    h, w = image.shape[:2]
    img_area = float(h * w)
    min_area = 0.003 * img_area
    max_area = 0.35 * img_area

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)

    _, otsu_inv = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    _, otsu_bin = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(blurred, 50, 150)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    candidates: list[tuple[float, float, np.ndarray]] = []
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    for mask in (otsu_inv, otsu_bin, edges_closed):
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, morph_kernel, iterations=1)
        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue

            peri = cv2.arcLength(cnt, True)
            if peri <= 0:
                continue
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue

            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            if rw <= 1 or rh <= 1:
                continue
            rect_area = rw * rh
            rectangularity = area / rect_area
            aspect = max(rw, rh) / min(rw, rh)
            if rectangularity < 0.85 or aspect > 4.0:
                continue

            box = np.int32(np.round(cv2.boxPoints(rect)))
            score = rectangularity * 10.0 + min(area / img_area, 0.25)
            candidates.append((score, max(rw, rh), box))

    if not candidates:
        raise ValueError(
            "Could not detect a 4-corner rectangular reference object. "
            "Ensure a flat card or calibration square is clearly visible, "
            "or try --ref-mode coin / --ref-mode manual."
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, long_side_px, best_box = candidates[0]
    pixels_per_mm = float(long_side_px) / float(ref_width_mm)
    return pixels_per_mm, best_box


def _mask_reference_rect(
    image: np.ndarray, ref_box: Optional[np.ndarray]
) -> np.ndarray:
    """Mask out the detected reference rectangle with the median background color."""
    if ref_box is None:
        return image.copy()

    masked = image.copy()
    bg_bgr = tuple(int(v) for v in np.median(image.reshape(-1, 3), axis=0))

    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [ref_box], 255)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    mask = cv2.dilate(mask, dilate_kernel, iterations=1)
    masked[mask > 0] = bg_bgr
    return masked


def _deduplicate_circles(
    circles: list[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """Remove overlapping duplicate circles, preserving Hough accumulator order."""
    kept: list[tuple[int, int, int]] = []
    for x, y, r in circles:
        too_close = False
        for kx, ky, kr in kept:
            dist = float(np.hypot(x - kx, y - ky))
            if dist < 0.75 * (r + kr):
                too_close = True
                break
        if not too_close:
            kept.append((x, y, r))
    return kept


def detect_circles(
    image: np.ndarray,
    pixels_per_mm: Optional[float] = None,
    ref_box: Optional[np.ndarray] = None,
    dp: float = 1.2,
    param1: float = 100.0,
    param2: float = 32.0,
    min_radius_px: Optional[int] = None,
    max_radius_px: Optional[int] = None,
    min_dist_px: Optional[int] = None,
) -> tuple[list[tuple[int, int, int]], np.ndarray, np.ndarray]:
    """Detect circular coins using Gaussian blur + HoughCircles.

    Returns (circles_xyr, blurred_gray, edges_image).
    """
    working = _mask_reference_rect(image, ref_box)
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2.0)
    edges = cv2.Canny(blurred, max(10.0, param1 * 0.5), param1)

    h, w = gray.shape[:2]
    min_dim = min(h, w)

    if pixels_per_mm is not None and pixels_per_mm > 0:
        auto_min_r = max(8, int(8.5 * pixels_per_mm))
        auto_max_r = max(auto_min_r + 4, int(15.0 * pixels_per_mm))
        auto_min_dist = max(16, int(18.0 * pixels_per_mm))
    else:
        auto_min_r = max(10, int(0.04 * min_dim))
        auto_max_r = max(auto_min_r + 10, int(0.25 * min_dim))
        auto_min_dist = max(20, int(0.10 * min_dim))

    min_r = min_radius_px if min_radius_px is not None else auto_min_r
    max_r = max_radius_px if max_radius_px is not None else auto_max_r
    min_dist = min_dist_px if min_dist_px is not None else auto_min_dist

    raw = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_r,
        maxRadius=max_r,
    )

    if raw is None:
        return [], blurred, edges

    parsed = [
        (int(round(c[0])), int(round(c[1])), int(round(c[2])))
        for c in raw[0]
        if 0 <= c[0] < w and 0 <= c[1] < h and c[2] > 0
    ]
    return _deduplicate_circles(parsed), blurred, edges


def analyze_coin_color(
    hsv_image: np.ndarray, x: int, y: int, radius_px: int
) -> tuple[str, float, float]:
    """Classify coin surface appearance from inner core vs outer ring HSV saturation."""
    h, w = hsv_image.shape[:2]
    x0 = max(0, x - radius_px - 1)
    x1 = min(w, x + radius_px + 2)
    y0 = max(0, y - radius_px - 1)
    y1 = min(h, y + radius_px + 2)

    patch = hsv_image[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)

    inner_mask = dist <= (0.48 * radius_px)
    outer_mask = (dist >= 0.62 * radius_px) & (dist <= 0.88 * radius_px)

    s_chan = patch[:, :, 1]
    s_inner = float(np.mean(s_chan[inner_mask])) if np.any(inner_mask) else 0.0
    s_outer = float(np.mean(s_chan[outer_mask])) if np.any(outer_mask) else 0.0

    if (s_inner - s_outer) >= 25.0 and s_inner >= 55.0:
        color_class = "bimetallic"
    elif s_inner >= 55.0 and s_outer >= 55.0 and abs(s_inner - s_outer) < 25.0:
        color_class = "gold"
    elif s_inner < 50.0 and s_outer < 50.0:
        color_class = "silver"
    else:
        color_class = "uncertain"

    return color_class, s_inner, s_outer


def classify_coin(
    hsv_image: np.ndarray,
    x: int,
    y: int,
    radius_px: int,
    pixels_per_mm: float,
    use_color_check: bool = True,
    max_tolerance_mm: float = 2.5,
) -> DetectedCoin:
    """Classify a single detected circle into an Egyptian coin denomination."""
    diameter_mm = (2.0 * float(radius_px)) / pixels_per_mm
    color_class, s_inner, s_outer = analyze_coin_color(hsv_image, x, y, radius_px)

    size_errors = {
        spec.label: abs(diameter_mm - spec.diameter_mm) for spec in EGYPTIAN_COINS
    }
    min_size_err = min(size_errors.values())

    if min_size_err > max_tolerance_mm:
        return DetectedCoin(
            x=x,
            y=y,
            radius_px=radius_px,
            diameter_mm=diameter_mm,
            label=UNKNOWN_SPEC.label,
            value_egp=UNKNOWN_SPEC.value_egp,
            color_class=color_class,
            s_inner=s_inner,
            s_outer=s_outer,
            confidence_note="out-of-range",
        )

    best_spec = EGYPTIAN_COINS[0]
    best_score = float("inf")
    best_size_err = float("inf")

    for spec in EGYPTIAN_COINS:
        size_err = size_errors[spec.label]
        if not use_color_check:
            score = size_err
        else:
            if color_class == spec.appearance or color_class == "uncertain":
                color_penalty = 0.0
            else:
                color_penalty = 4.5
            score = size_err + color_penalty

        if score < best_score - 1e-6 or (
            abs(score - best_score) <= 1e-6 and size_err < best_size_err
        ):
            best_score = score
            best_size_err = size_err
            best_spec = spec

    return DetectedCoin(
        x=x,
        y=y,
        radius_px=radius_px,
        diameter_mm=diameter_mm,
        label=best_spec.label,
        value_egp=best_spec.value_egp,
        color_class=color_class,
        s_inner=s_inner,
        s_outer=s_outer,
        confidence_note="size+color" if use_color_check else "size-only",
    )


def _compute_pill_rect(
    text_lines: list[str],
    anchor_x: int,
    anchor_y: int,
    w: int,
    h: int,
    scale: float = 0.48,
) -> tuple[tuple[int, int, int, int], list[tuple[int, int]], int, int]:
    """Compute clamped bounding rectangle and text layout metrics for a pill label."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    pad_x = 6
    pad_y = 5
    line_gap = 4

    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in text_lines]
    box_w = max(sz[0] for sz in sizes) + 2 * pad_x
    line_h = max(sz[1] for sz in sizes)
    box_h = len(text_lines) * line_h + (len(text_lines) - 1) * line_gap + 2 * pad_y

    x0 = max(6, min(w - box_w - 6, anchor_x - box_w // 2))
    y0 = max(6, min(h - box_h - 6, anchor_y))
    return (x0, y0, x0 + box_w, y0 + box_h), sizes, line_h, line_gap


def _rects_overlap(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 4
) -> bool:
    """Return True if two (x0, y0, x1, y1) rectangles overlap."""
    return not (
        a[2] + pad <= b[0]
        or a[0] >= b[2] + pad
        or a[3] + pad <= b[1]
        or a[1] >= b[3] + pad
    )


def _draw_pill_label(
    canvas: np.ndarray,
    text_lines: list[str],
    anchor_x: int,
    anchor_y: int,
    accent_bgr: tuple[int, int, int],
    occupied_rects: Optional[list[tuple[int, int, int, int]]] = None,
    alt_anchors: Optional[list[tuple[int, int]]] = None,
) -> tuple[int, int, int, int]:
    """Draw a compact dark-backed text pill avoiding occupied boxes where possible."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    pad_x = 6
    pad_y = 5

    candidates = [(anchor_x, anchor_y)]
    if alt_anchors:
        candidates.extend(alt_anchors)

    chosen_rect = None
    chosen_meta = None
    for cx, cy in candidates:
        rect, sizes, line_h, line_gap = _compute_pill_rect(text_lines, cx, cy, w, h, scale)
        if occupied_rects is None or not any(_rects_overlap(rect, occ) for occ in occupied_rects):
            chosen_rect = rect
            chosen_meta = (sizes, line_h, line_gap)
            break

    if chosen_rect is None:
        chosen_rect, sizes, line_h, line_gap = _compute_pill_rect(
            text_lines, anchor_x, anchor_y, w, h, scale
        )
    else:
        sizes, line_h, line_gap = chosen_meta

    x0, y0, x1, y1 = chosen_rect
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (24, 24, 24), -1)
    cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0.0, canvas)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), accent_bgr, 1, cv2.LINE_AA)

    curr_y = y0 + pad_y + line_h
    for idx, line in enumerate(text_lines):
        color = accent_bgr if idx == 0 else (235, 235, 235)
        cv2.putText(
            canvas,
            line,
            (x0 + pad_x, curr_y),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        curr_y += line_h + line_gap

    if occupied_rects is not None:
        occupied_rects.append(chosen_rect)
    return chosen_rect


def render_annotated(image: np.ndarray, result: CountResult) -> np.ndarray:
    """Render annotated circles, reference rectangle, coin labels, and summary HUD."""
    canvas = image.copy()
    h, w = canvas.shape[:2]

    # Top-left semi-transparent HUD geometry computed first so pills avoid overlapping it
    mode_str = "Size + Color" if result.use_color_check else "Size Only"
    hud_lines = [
        f"Total: {result.total_egp:.2f} EGP  ({len(result.coins)} coins)",
        f"1 EGP: {result.counts.get('1 EGP', 0)} | 50 PT: {result.counts.get('50 PT', 0)} | 25 PT: {result.counts.get('25 PT', 0)}",
        f"Scale: {result.pixels_per_mm:.2f} px/mm ({result.ref_mode})",
        f"Classifier: {mode_str}",
    ]
    if result.counts.get("Unknown", 0) > 0:
        hud_lines.append(f"Unknown: {result.counts['Unknown']}")

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.56
    thickness = 1
    pad = 12
    line_gap = 8
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in hud_lines]
    hud_w = max(sz[0] for sz in sizes) + 2 * pad
    line_h = max(sz[1] for sz in sizes)
    hud_h = len(hud_lines) * line_h + (len(hud_lines) - 1) * line_gap + 2 * pad

    x0, y0 = 14, 14
    hud_rect = (x0, y0, x0 + hud_w, y0 + hud_h)
    occupied_rects: list[tuple[int, int, int, int]] = [hud_rect]

    # Reference rectangle overlay (label placed neatly inside top-center of box)
    if result.ref_box is not None:
        cyan = (255, 220, 0)
        cv2.polylines(canvas, [result.ref_box], True, cyan, 2, cv2.LINE_AA)
        rx = int(np.mean(result.ref_box[:, 0]))
        ry_in = int(np.min(result.ref_box[:, 1])) + 12
        ry_out = int(np.max(result.ref_box[:, 1])) + 6
        _draw_pill_label(
            canvas,
            [
                f"Ref: {result.ref_width_mm:.1f}mm",
                f"{result.pixels_per_mm:.2f} px/mm",
            ],
            rx,
            ry_in,
            cyan,
            occupied_rects=occupied_rects,
            alt_anchors=[(rx, ry_out)],
        )

    # Coin detections
    for coin in result.coins:
        spec = SPEC_BY_LABEL.get(coin.label, UNKNOWN_SPEC)
        color = spec.color_bgr
        cv2.circle(canvas, (coin.x, coin.y), coin.radius_px, color, 3, cv2.LINE_AA)
        cv2.circle(canvas, (coin.x, coin.y), 3, (255, 255, 255), -1, cv2.LINE_AA)

        below = (coin.x, coin.y + coin.radius_px + 6)
        above = (coin.x, coin.y - coin.radius_px - 46)
        center = (coin.x, coin.y - 20)
        _draw_pill_label(
            canvas,
            [coin.label, f"{coin.diameter_mm:.1f}mm | {coin.color_class}"],
            below[0],
            below[1],
            color,
            occupied_rects=occupied_rects,
            alt_anchors=[above, center],
        )

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + hud_w, y0 + hud_h), (18, 20, 24), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0.0, canvas)
    cv2.rectangle(canvas, (x0, y0), (x0 + hud_w, y0 + hud_h), (90, 95, 110), 1, cv2.LINE_AA)

    curr_y = y0 + pad + line_h
    for idx, line in enumerate(hud_lines):
        text_color = (0, 215, 255) if idx == 0 else (235, 238, 242)
        text_thick = 2 if idx == 0 else 1
        cv2.putText(
            canvas,
            line,
            (x0 + pad, curr_y),
            font,
            scale,
            text_color,
            text_thick,
            cv2.LINE_AA,
        )
        curr_y += line_h + line_gap

    return canvas


def render_debug_panel(result: CountResult) -> np.ndarray:
    """Render a 2x2 grid showing Input, Blurred Grayscale, Masked Edges+Circles, and Annotated Result."""
    input_img = result.debug_stages["input"]
    blurred_bgr = cv2.cvtColor(result.debug_stages["blurred"], cv2.COLOR_GRAY2BGR)
    edges_bgr = cv2.cvtColor(result.debug_stages["edges"], cv2.COLOR_GRAY2BGR)
    annotated = result.debug_stages["annotated"]

    # Overlay raw detected circles onto the edges panel
    for coin in result.coins:
        cv2.circle(edges_bgr, (coin.x, coin.y), coin.radius_px, (0, 255, 120), 2, cv2.LINE_AA)
        cv2.circle(edges_bgr, (coin.x, coin.y), 2, (0, 120, 255), -1, cv2.LINE_AA)

    panels = [
        ("1. Input", input_img),
        ("2. Blurred Grayscale", blurred_bgr),
        ("3. Masked Edges & Circles", edges_bgr),
        ("4. Annotated Result", annotated),
    ]

    h, w = input_img.shape[:2]
    target_w = min(640, max(480, w // 2))
    target_h = int(round(target_w * (h / float(w))))

    styled_panels: list[np.ndarray] = []
    for title, panel in panels:
        resized = cv2.resize(panel, (target_w, target_h), interpolation=cv2.INTER_AREA)
        header = np.full((34, target_w, 3), (22, 24, 28), dtype=np.uint8)
        cv2.putText(
            header,
            title,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (240, 242, 245),
            1,
            cv2.LINE_AA,
        )
        styled_panels.append(np.vstack([header, resized]))

    top_row = np.hstack([styled_panels[0], styled_panels[1]])
    bot_row = np.hstack([styled_panels[2], styled_panels[3]])
    return np.vstack([top_row, bot_row])


def analyze_image(
    image_path: Path | str,
    ref_mode: str = "rect",
    ref_width_mm: Optional[float] = None,
    pixels_per_mm: Optional[float] = None,
    use_color_check: bool = True,
    param1: float = 100.0,
    param2: float = 32.0,
    dp: float = 1.2,
    max_tolerance_mm: float = 2.5,
) -> CountResult:
    """Run the full coin detection, calibration, classification, and visualization pipeline."""
    path = Path(image_path)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")

    ref_box: Optional[np.ndarray] = None
    if ref_mode == "rect":
        width_mm = 50.0 if ref_width_mm is None else float(ref_width_mm)
        px_per_mm, ref_box = calibrate_from_rect(image, width_mm)
        circles, blurred, edges = detect_circles(
            image,
            pixels_per_mm=px_per_mm,
            ref_box=ref_box,
            dp=dp,
            param1=param1,
            param2=param2,
        )
    elif ref_mode == "coin":
        width_mm = 25.0 if ref_width_mm is None else float(ref_width_mm)
        circles, blurred, edges = detect_circles(
            image,
            pixels_per_mm=None,
            ref_box=None,
            dp=dp,
            param1=param1,
            param2=param2,
        )
        if not circles:
            raise ValueError("No circles detected for coin-based scale calibration.")
        max_r = max(c[2] for c in circles)
        px_per_mm = (2.0 * float(max_r)) / width_mm
        min_plausible_r = max(8, int(8.0 * px_per_mm))
        max_plausible_r = int(15.0 * px_per_mm)
        circles = [c for c in circles if min_plausible_r <= c[2] <= max_plausible_r]
    elif ref_mode == "manual":
        if pixels_per_mm is None or pixels_per_mm <= 0:
            raise ValueError("--pixels-per-mm must be a positive number in manual mode.")
        width_mm = 0.0 if ref_width_mm is None else float(ref_width_mm)
        px_per_mm = float(pixels_per_mm)
        circles, blurred, edges = detect_circles(
            image,
            pixels_per_mm=px_per_mm,
            ref_box=None,
            dp=dp,
            param1=param1,
            param2=param2,
        )
    else:
        raise ValueError(f"Unsupported ref_mode: {ref_mode}")

    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    detected_coins: list[DetectedCoin] = []
    counts: dict[str, int] = {spec.label: 0 for spec in EGYPTIAN_COINS}

    for x, y, r in sorted(circles, key=lambda c: (c[1], c[0])):
        coin = classify_coin(
            hsv_image=hsv_image,
            x=x,
            y=y,
            radius_px=r,
            pixels_per_mm=px_per_mm,
            use_color_check=use_color_check,
            max_tolerance_mm=max_tolerance_mm,
        )
        detected_coins.append(coin)
        counts[coin.label] = counts.get(coin.label, 0) + 1

    total_egp = sum(coin.value_egp for coin in detected_coins)

    result = CountResult(
        image_path=path,
        ref_mode=ref_mode,
        ref_width_mm=width_mm,
        pixels_per_mm=px_per_mm,
        use_color_check=use_color_check,
        coins=detected_coins,
        counts=counts,
        total_egp=total_egp,
        ref_box=ref_box,
    )
    annotated = render_annotated(image, result)
    result.debug_stages = {
        "input": image,
        "blurred": blurred,
        "edges": edges,
        "annotated": annotated,
    }
    return result
