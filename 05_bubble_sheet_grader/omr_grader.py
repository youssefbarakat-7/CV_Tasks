"""Core OMR pipeline: marker/page rectification, adaptive threshold, bubble grading, and item analysis."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class AnswerKey:
    """Exam configuration and ground-truth answers."""

    num_choices: int
    choices: list[str]
    columns: int
    answers: dict[int, str]

    @property
    def num_questions(self) -> int:
        return len(self.answers)


@dataclass
class GraderConfig:
    """Thresholds and rectification mode for bubble-sheet grading."""

    rectify_mode: str = "markers"  # "markers" or "page"
    fill_thresh: float = 0.42
    ambiguous_low: float = 0.20


@dataclass
class QuestionGrade:
    """Grading outcome for one multiple-choice question."""

    question_num: int
    expected: str
    selected: Optional[str]
    status: str  # "CORRECT", "WRONG", "BLANK", "MULTIPLE", "AMBIGUOUS"
    score: int
    needs_review: bool
    fill_ratios: list[float]
    bubbles_xyr: list[tuple[int, int, int]]


@dataclass
class SheetResult:
    """Full grading result and intermediate visual stages for one sheet."""

    sheet_path: Path
    rectify_mode: str
    score: int
    total_questions: int
    percentage: float
    needs_manual_review: bool
    flagged_questions: list[int]
    questions: list[QuestionGrade]
    debug_stages: dict[str, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert sheet result into a JSON-serializable dictionary."""
        return {
            "sheet": self.sheet_path.name,
            "rectify_mode": self.rectify_mode,
            "score": int(self.score),
            "total_questions": int(self.total_questions),
            "percentage": round(float(self.percentage), 2),
            "needs_manual_review": bool(self.needs_manual_review),
            "flagged_questions": [int(q) for q in self.flagged_questions],
            "questions": [
                {
                    "q": q.question_num,
                    "expected": q.expected,
                    "selected": q.selected,
                    "status": q.status,
                    "score": q.score,
                    "needs_review": q.needs_review,
                    "fill_ratios": [round(float(f), 3) for f in q.fill_ratios],
                }
                for q in self.questions
            ],
        }


def load_answer_key(path: Path | str) -> AnswerKey:
    """Load answer key JSON configuration."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    choices = list(data["choices"])
    answers = {int(k): str(v).upper() for k, v in data["answers"].items()}
    return AnswerKey(
        num_choices=int(data["num_choices"]),
        choices=choices,
        columns=int(data.get("columns", 1)),
        answers=answers,
    )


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
    center = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - center[1], arr[:, 0] - center[0])
    ordered = arr[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def _find_fiducial_markers(image: np.ndarray) -> Optional[np.ndarray]:
    """Detect the 4 solid black square corner markers on a printed quiz sheet."""
    h, w = image.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    _, otsu_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    morph_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean = cv2.morphologyEx(otsu_inv, cv2.MORPH_OPEN, morph_k)

    contours, _ = cv2.findContours(clean, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, np.ndarray]] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 0.0005 * img_area or area > 0.03 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw <= 2 or rh <= 2:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        solidity = area / max(rw * rh, 1.0)
        if aspect > 1.40 or solidity < 0.84:
            continue

        # Verify dark interior fill and bright surrounding paper collar
        x, y, bw, bh = cv2.boundingRect(cnt)
        roi_inv = clean[y : y + bh, x : x + bw]
        fill_frac = float(np.mean(roi_inv > 0))
        if fill_frac < 0.72:
            continue

        pad = max(6, int(0.35 * max(bw, bh)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        collar = gray[y0:y1, x0:x1]
        inner_val = float(np.mean(gray[y : y + bh, x : x + bw]))
        outer_p80 = float(np.percentile(collar, 80))
        if (outer_p80 - inner_val) < 45.0:
            continue

        m = cv2.moments(cnt)
        if m["m00"] <= 1e-5:
            continue
        cx = float(m["m10"] / m["m00"])
        cy = float(m["m01"] / m["m00"])
        candidates.append((area, np.array([cx, cy], dtype=np.float32)))

    if len(candidates) < 4:
        return None

    # Group near-duplicate inner/outer marker detections by proximity
    candidates.sort(key=lambda item: item[0], reverse=True)
    pts: list[np.ndarray] = []
    min_sep = 0.04 * min(h, w)
    for _, pt in candidates:
        if all(float(np.linalg.norm(pt - p)) >= min_sep for p in pts):
            pts.append(pt)

    if len(pts) < 4:
        return None

    if len(pts) > 4:
        # Select the 4 points closest to the 4 sheet corners
        img_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        chosen: list[np.ndarray] = []
        used = set()
        for corner in img_corners:
            best_i = min(
                (i for i in range(len(pts)) if i not in used),
                key=lambda i: float(np.linalg.norm(pts[i] - corner)),
            )
            used.add(best_i)
            chosen.append(pts[best_i])
        pts = chosen

    return order_corners(np.stack(pts, axis=0))


def _find_page_outline(image: np.ndarray) -> Optional[np.ndarray]:
    """Detect outer 4-corner page quad for standard bubble sheets without fiducial squares."""
    h, w = image.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, close_k)
    blurred = cv2.GaussianBlur(closed, (5, 5), 1.0)

    med = float(np.median(blurred))
    edges = cv2.Canny(blurred, max(15, int(0.5 * med)), min(240, max(60, int(1.33 * med))))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    _, otsu_bin = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    best_score = -1.0
    best_quad: Optional[np.ndarray] = None
    for mask in (edges, otsu_bin):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
            area = float(cv2.contourArea(cnt))
            if area < 0.12 * img_area:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri <= 0:
                continue
            for eps in (0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    ordered = order_corners(approx)
                    quad_area = float(cv2.contourArea(ordered))
                    fit = min(area, quad_area) / max(area, quad_area, 1.0)
                    score = area * fit * (1.0 - 4.0 * eps)
                    if score > best_score:
                        best_score = score
                        best_quad = ordered
                    break
    return best_quad


def rectify_sheet(
    image: np.ndarray, rectify_mode: str = "markers"
) -> tuple[np.ndarray, np.ndarray, str]:
    """Rectify sheet photo to canonical top-down dimensions.

    Returns (rectified_bgr, input_overlay_bgr, used_mode).
    """
    h, w = image.shape[:2]
    overlay = image.copy()

    if rectify_mode == "markers":
        pts = _find_fiducial_markers(image)
        if pts is not None:
            out_w, out_h = 900, 1200
            dst = np.array(
                [[60, 60], [840, 60], [840, 1140], [60, 1140]], dtype=np.float32
            )
            M = cv2.getPerspectiveTransform(pts, dst)
            rectified = cv2.warpPerspective(image, M, (out_w, out_h), flags=cv2.INTER_CUBIC)

            cv2.polylines(overlay, [np.int32(np.round(pts))], True, (0, 225, 90), 3, cv2.LINE_AA)
            for tag, (cx, cy) in zip(("TL", "TR", "BR", "BL"), pts):
                cv2.circle(overlay, (int(cx), int(cy)), 9, (0, 185, 255), -1, cv2.LINE_AA)
                cv2.putText(
                    overlay,
                    tag,
                    (int(cx) + 10, max(24, int(cy) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 215, 255),
                    2,
                    cv2.LINE_AA,
                )
            return rectified, overlay, "markers"
        raise ValueError(
            "Could not detect 4 corner fiducial markers. "
            "If this sheet has no black corner squares, try --rectify page."
        )

    if rectify_mode == "page":
        pts = _find_page_outline(image)
        if pts is not None:
            out_w, out_h = 600, 800
            dst = np.array(
                [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                dtype=np.float32,
            )
            M = cv2.getPerspectiveTransform(pts, dst)
            rectified = cv2.warpPerspective(image, M, (out_w, out_h), flags=cv2.INTER_CUBIC)
            cv2.polylines(overlay, [np.int32(np.round(pts))], True, (0, 225, 90), 3, cv2.LINE_AA)
            return rectified, overlay, "page"

        # Already flat / full-frame scan fallback
        rectified = cv2.resize(image, (600, 800), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(overlay, (4, 4), (w - 5, h - 5), (0, 215, 255), 3)
        return rectified, overlay, "page-fullframe"

    raise ValueError(f"Unsupported rectify_mode: {rectify_mode}")


def binarize_sheet(rectified_bgr: np.ndarray) -> np.ndarray:
    """Normalize sheet illumination and return inverted binary mask (marks = 255)."""
    gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    k = max(51, (min(h, w) // 8) | 1)
    bg = cv2.GaussianBlur(gray.astype(np.float32), (k, k), 0)
    norm = np.clip((gray.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0, 0, 255).astype(np.uint8)
    denoised = cv2.GaussianBlur(norm, (3, 3), 0.6)
    return cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=95,
        C=16,
    )


def _deduplicate_bubbles(
    bubbles: list[tuple[int, int, int]]
) -> list[tuple[int, int, int]]:
    """Keep outer circle when concentric inner/outer ring contours overlap."""
    bubbles_sorted = sorted(bubbles, key=lambda b: b[2], reverse=True)
    kept: list[tuple[int, int, int]] = []
    for cx, cy, r in bubbles_sorted:
        if all(float(np.hypot(cx - kx, cy - ky)) >= 0.65 * (r + kr) for kx, ky, kr in kept):
            kept.append((cx, cy, r))
    return kept


def detect_bubbles(
    bin_inv: np.ndarray,
    key: AnswerKey,
    rectify_mode: str,
) -> list[list[tuple[int, int, int]]]:
    """Extract and group bubble contours into ordered question rows."""
    h, w = bin_inv.shape[:2]
    min_dia = w * 0.028
    max_dia = w * (0.14 if key.columns == 1 else 0.085)

    cnts, _ = cv2.findContours(bin_inv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    raw_bubbles: list[tuple[int, int, int]] = []

    for cnt in cnts:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw <= 4 or bh <= 4:
            continue
        aspect = bw / float(bh)
        dia = 0.5 * (bw + bh)
        if aspect < 0.70 or aspect > 1.42 or dia < min_dia or dia > max_dia:
            continue

        area = float(cv2.contourArea(cnt))
        peri = float(cv2.arcLength(cnt, True))
        if peri <= 0:
            continue
        circularity = 4.0 * np.pi * area / (peri * peri)
        if circularity < 0.56:
            continue

        cx = int(round(x + bw * 0.5))
        cy = int(round(y + bh * 0.5))
        r = int(round(0.5 * dia))

        # Exclude header band and corner markers on our printed marker template
        if rectify_mode == "markers":
            if cy < 150 or cy > (h - 65) or cx < 75 or cx > (w - 75):
                continue

        raw_bubbles.append((cx, cy, r))

    unique = _deduplicate_bubbles(raw_bubbles)
    if not unique:
        raise ValueError("No circular bubbles detected on rectified sheet.")

    median_dia = float(np.median([2 * b[2] for b in unique]))
    y_tol = 0.65 * median_dia

    # Partition into columns (left -> right)
    col_buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(key.columns)]
    for b in unique:
        col_idx = min(key.columns - 1, int(b[0] / (w / float(key.columns))))
        col_buckets[col_idx].append(b)

    all_rows: list[list[tuple[int, int, int]]] = []
    for col_items in col_buckets:
        col_items.sort(key=lambda b: b[1])
        rows: list[list[tuple[int, int, int]]] = []
        for b in col_items:
            if not rows:
                rows.append([b])
                continue
            ref_y = float(np.mean([p[1] for p in rows[-1]]))
            if abs(b[1] - ref_y) <= y_tol:
                rows[-1].append(b)
            else:
                rows.append([b])

        valid_rows = [
            sorted(row, key=lambda p: p[0])
            for row in rows
            if len(row) == key.num_choices
        ]
        all_rows.extend(valid_rows)

    if len(all_rows) != key.num_questions:
        raise ValueError(
            f"Expected {key.num_questions} bubble rows ({key.columns} col x {key.num_choices} choices), "
            f"but detected {len(all_rows)} complete rows."
        )
    return all_rows


def _compute_soft_darkness(rectified_bgr: np.ndarray) -> np.ndarray:
    """Return shadow-normalized [0, 1] mark darkness map (0 = paper, 1 = dark ink)."""
    gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    k = max(91, (min(h, w) // 4) | 1)
    bg = cv2.GaussianBlur(gray.astype(np.float32), (k, k), 0)
    norm = np.clip((gray.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0, 0, 255)
    return np.clip((245.0 - norm) / 200.0, 0.0, 1.0).astype(np.float32)


def _measure_fill_ratio(darkness_map: np.ndarray, cx: int, cy: int, r: int) -> float:
    """Average mark darkness inside inner 0.72*r bubble core."""
    h, w = darkness_map.shape[:2]
    inner_r = max(4, int(round(0.72 * r)))
    x0, x1 = max(0, cx - inner_r), min(w, cx + inner_r + 1)
    y0, y1 = max(0, cy - inner_r), min(h, cy + inner_r + 1)
    patch = darkness_map[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (inner_r ** 2)
    if not np.any(mask):
        return 0.0
    return float(np.mean(patch[mask]))


def grade_sheet(
    sheet_path: Path | str,
    key: AnswerKey,
    config: Optional[GraderConfig] = None,
) -> SheetResult:
    """Run full rectification, binarization, bubble detection, and grading on one sheet."""
    cfg = config or GraderConfig()
    path = Path(sheet_path)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Unable to read sheet image: {path}")

    rectified, overlay, used_mode = rectify_sheet(image, rectify_mode=cfg.rectify_mode)
    bin_inv = binarize_sheet(rectified)
    darkness_map = _compute_soft_darkness(rectified)
    rows = detect_bubbles(bin_inv, key, rectify_mode=cfg.rectify_mode)

    contour_vis = rectified.copy()
    questions: list[QuestionGrade] = []
    total_score = 0
    flagged: list[int] = []

    for q_idx, row in enumerate(rows, start=1):
        expected = key.answers[q_idx]
        ratios = [_measure_fill_ratio(darkness_map, cx, cy, r) for cx, cy, r in row]
        for cx, cy, r in row:
            cv2.circle(contour_vis, (cx, cy), r, (255, 190, 0), 2, cv2.LINE_AA)

        marked = [i for i, f in enumerate(ratios) if f >= cfg.fill_thresh]
        ambiguous = [
            i for i, f in enumerate(ratios) if cfg.ambiguous_low <= f < cfg.fill_thresh
        ]

        if len(marked) > 1:
            selected = "/".join(key.choices[i] for i in marked)
            status = "MULTIPLE"
            needs_review = True
            q_score = 0
        elif len(marked) == 1 and len(ambiguous) >= 1:
            selected = f"{key.choices[marked[0]]}?"
            status = "AMBIGUOUS"
            needs_review = True
            q_score = 0
        elif len(marked) == 0 and len(ambiguous) >= 1:
            selected = f"{key.choices[ambiguous[0]]}?"
            status = "AMBIGUOUS"
            needs_review = True
            q_score = 0
        elif len(marked) == 0:
            selected = None
            status = "BLANK"
            needs_review = False
            q_score = 0
        else:
            choice = key.choices[marked[0]]
            selected = choice
            needs_review = False
            if choice == expected:
                status = "CORRECT"
                q_score = 1
            else:
                status = "WRONG"
                q_score = 0

        total_score += q_score
        if needs_review:
            flagged.append(q_idx)

        questions.append(
            QuestionGrade(
                question_num=q_idx,
                expected=expected,
                selected=selected,
                status=status,
                score=q_score,
                needs_review=needs_review,
                fill_ratios=ratios,
                bubbles_xyr=row,
            )
        )

    n_q = key.num_questions
    pct = 100.0 * float(total_score) / max(n_q, 1)

    result = SheetResult(
        sheet_path=path,
        rectify_mode=used_mode,
        score=total_score,
        total_questions=n_q,
        percentage=pct,
        needs_manual_review=bool(flagged),
        flagged_questions=flagged,
        questions=questions,
    )
    graded_vis = render_graded_sheet(rectified, key, result)
    result.debug_stages = {
        "input_overlay": overlay,
        "bin_inv": cv2.cvtColor(bin_inv, cv2.COLOR_GRAY2BGR),
        "contours": contour_vis,
        "graded": graded_vis,
    }
    return result


def render_graded_sheet(
    rectified: np.ndarray, key: AnswerKey, result: SheetResult
) -> np.ndarray:
    """Annotate graded bubbles, true answers, manual-review warnings, and top score banner."""
    canvas = rectified.copy()
    h, w = canvas.shape[:2]

    for q in result.questions:
        exp_idx = key.choices.index(q.expected)
        if q.status == "CORRECT":
            sel_idx = key.choices.index(q.selected)  # type: ignore[arg-type]
            cx, cy, r = q.bubbles_xyr[sel_idx]
            cv2.circle(canvas, (cx, cy), r + 3, (40, 200, 60), 3, cv2.LINE_AA)
        elif q.status in ("WRONG", "BLANK"):
            if q.status == "WRONG" and q.selected in key.choices:
                sel_idx = key.choices.index(q.selected)
                sx, sy, sr = q.bubbles_xyr[sel_idx]
                cv2.circle(canvas, (sx, sy), sr + 3, (50, 55, 235), 3, cv2.LINE_AA)
            ex, ey, er = q.bubbles_xyr[exp_idx]
            cv2.circle(canvas, (ex, ey), er + 3, (40, 200, 60), 2, cv2.LINE_AA)
        else:  # MULTIPLE or AMBIGUOUS
            for idx, (cx, cy, r) in enumerate(q.bubbles_xyr):
                if q.fill_ratios[idx] >= 0.19:
                    cv2.circle(canvas, (cx, cy), r + 3, (0, 175, 255), 3, cv2.LINE_AA)
            lx, ly, lr = q.bubbles_xyr[-1]
            tx = min(w - 64, lx + lr + 6)
            cv2.putText(
                canvas,
                "REV",
                (tx, ly + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 140, 255),
                2,
                cv2.LINE_AA,
            )

    # Top score banner
    banner_h = 56 if result.needs_manual_review else 40
    banner = np.full((banner_h, w, 3), (20, 22, 26), dtype=np.uint8)
    badge_color = (0, 175, 255) if result.needs_manual_review else (80, 225, 130)
    status_txt = "MANUAL REVIEW" if result.needs_manual_review else "AUTO-GRADED OK"
    line1 = (
        f"{result.sheet_path.stem}  |  Score: {result.score}/{result.total_questions} "
        f"({result.percentage:.0f}%)  |  {status_txt}"
    )
    cv2.putText(banner, line1, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, badge_color, 1, cv2.LINE_AA)
    if result.needs_manual_review:
        q_list = ", ".join(f"Q{q}" for q in result.flagged_questions)
        cv2.putText(
            banner,
            f"Flagged for review: {q_list}",
            (14, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (230, 234, 238),
            1,
            cv2.LINE_AA,
        )
    return np.vstack([banner, canvas])


def _letterbox_to_box(image: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(
        image,
        (nw, nh),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )
    canvas = np.full((target_h, target_w, 3), (24, 26, 30), dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def render_pipeline_visual(result: SheetResult) -> np.ndarray:
    """Render 2x2 debug pipeline grid with stacked dark headers."""
    panel_w, panel_h = 540, 680
    panels = [
        (f"1. Input & Homography ({result.rectify_mode})", result.debug_stages["input_overlay"]),
        ("2. Shadow-Normalized Threshold", result.debug_stages["bin_inv"]),
        ("3. Detected Bubble Contours", result.debug_stages["contours"]),
        ("4. Graded Output", result.debug_stages["graded"]),
    ]
    styled = []
    for title, img in panels:
        box = _letterbox_to_box(img, panel_w, panel_h)
        hdr = np.full((34, panel_w, 3), (22, 24, 28), dtype=np.uint8)
        cv2.putText(hdr, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 242, 245), 1, cv2.LINE_AA)
        styled.append(np.vstack([hdr, box]))
    return np.vstack([np.hstack([styled[0], styled[1]]), np.hstack([styled[2], styled[3]])])


def compute_item_analysis(results: list[SheetResult]) -> tuple[list[dict], dict]:
    """Compute per-question facility (%) and class-level statistics."""
    if not results:
        return [], {}
    n_sheets = len(results)
    n_q = results[0].total_questions
    per_q: list[dict] = []

    for q_idx in range(n_q):
        q_num = q_idx + 1
        correct = sum(1 for r in results if r.questions[q_idx].status == "CORRECT")
        wrong = sum(1 for r in results if r.questions[q_idx].status == "WRONG")
        blank = sum(1 for r in results if r.questions[q_idx].status == "BLANK")
        flagged = sum(1 for r in results if r.questions[q_idx].needs_review)
        per_q.append(
            {
                "question": q_num,
                "key": results[0].questions[q_idx].expected,
                "facility_pct": round(100.0 * correct / n_sheets, 1),
                "wrong_pct": round(100.0 * wrong / n_sheets, 1),
                "blank_pct": round(100.0 * blank / n_sheets, 1),
                "flagged_count": flagged,
            }
        )

    scores = [r.percentage for r in results]
    summary = {
        "sheets_graded": n_sheets,
        "mean_pct": round(float(np.mean(scores)), 1),
        "min_pct": round(float(np.min(scores)), 1),
        "max_pct": round(float(np.max(scores)), 1),
        "manual_review_sheets": sum(1 for r in results if r.needs_manual_review),
    }
    return per_q, summary


def render_item_analysis_chart(
    item_analysis: list[dict], summary: dict
) -> np.ndarray:
    """Render a clean facility-per-question bar chart."""
    n_q = len(item_analysis)
    w = max(960, 140 + n_q * 48)
    h = 540
    canvas = np.full((h, w, 3), (24, 26, 30), dtype=np.uint8)

    # Title banner
    title = (
        f"Class Item Analysis ({summary['sheets_graded']} sheets)  |  "
        f"Mean: {summary['mean_pct']:.1f}%  (Min {summary['min_pct']:.0f}%, Max {summary['max_pct']:.0f}%)  |  "
        f"Manual Review: {summary['manual_review_sheets']} sheet(s)"
    )
    cv2.putText(canvas, title, (28, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 242, 245), 1, cv2.LINE_AA)

    left, right, top, bottom = 75, w - 35, 85, h - 75
    chart_h = bottom - top
    cv2.line(canvas, (left, top), (left, bottom), (130, 136, 150), 2)
    cv2.line(canvas, (left, bottom), (right, bottom), (130, 136, 150), 2)

    for pct in (0, 25, 50, 75, 100):
        y = bottom - int(round((pct / 100.0) * chart_h))
        cv2.line(canvas, (left, y), (right, y), (46, 50, 58), 1)
        cv2.putText(canvas, f"{pct}%", (18, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 186, 198), 1, cv2.LINE_AA)

    slot_w = (right - left) / float(max(n_q, 1))
    bar_w = max(14, int(slot_w * 0.62))

    for idx, item in enumerate(item_analysis):
        fac = float(item["facility_pct"])
        cx = int(left + (idx + 0.5) * slot_w)
        x0 = cx - bar_w // 2
        x1 = x0 + bar_w
        bar_h = int(round((fac / 100.0) * chart_h))
        y0 = bottom - bar_h

        if fac >= 70.0:
            col = (70, 200, 95)
        elif fac >= 40.0:
            col = (40, 185, 240)
        else:
            col = (60, 75, 235)

        cv2.rectangle(canvas, (x0, y0), (x1, bottom), col, -1)
        cv2.putText(canvas, f"{fac:.0f}", (x0, max(top - 6, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 238, 242), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Q{item['question']}", (x0, bottom + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 215, 224), 1, cv2.LINE_AA)
        if item["flagged_count"] > 0:
            cv2.putText(canvas, f"!{item['flagged_count']}", (x0, bottom + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 175, 255), 1, cv2.LINE_AA)

    return canvas
