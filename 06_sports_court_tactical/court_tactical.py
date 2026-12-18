"""Core sports court line detector, homography warp, and tactical player/ball projector."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class CourtTemplate:
    """Parametric dimensions and canvas geometry for a sports court."""

    name: str
    width_m: float
    length_m: float
    canvas_w: int
    canvas_h: int
    pad: int = 50

    @property
    def corners_px(self) -> np.ndarray:
        """Ordered [TL, TR, BR, BL] pixel corners of the playable boundary."""
        x0, y0 = float(self.pad), float(self.pad)
        x1 = float(self.canvas_w - self.pad)
        y1 = float(self.canvas_h - self.pad)
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

    def px_to_meters(self, tx: float, ty: float) -> tuple[float, float]:
        """Convert canonical tactical diagram pixel coordinates to court meters."""
        x0, y0 = float(self.pad), float(self.pad)
        inner_w = float(self.canvas_w - 2 * self.pad)
        inner_h = float(self.canvas_h - 2 * self.pad)
        xm = ((tx - x0) / inner_w) * self.width_m
        ym = ((ty - y0) / inner_h) * self.length_m
        return xm, ym

    def meters_to_px(self, xm: float, ym: float) -> tuple[int, int]:
        """Convert real-world court meters to canonical tactical diagram pixels."""
        x0, y0 = float(self.pad), float(self.pad)
        inner_w = float(self.canvas_w - 2 * self.pad)
        inner_h = float(self.canvas_h - 2 * self.pad)
        px = int(round(x0 + (xm / self.width_m) * inner_w))
        py = int(round(y0 + (ym / self.length_m) * inner_h))
        return px, py


COURT_TEMPLATES: dict[str, CourtTemplate] = {
    "futsal": CourtTemplate("futsal", width_m=40.0, length_m=20.0, canvas_w=900, canvas_h=500, pad=50),
    "basketball": CourtTemplate("basketball", width_m=28.0, length_m=15.0, canvas_w=900, canvas_h=520, pad=50),
    "tennis": CourtTemplate("tennis", width_m=10.97, length_m=23.77, canvas_w=560, canvas_h=940, pad=50),
}


@dataclass(frozen=True)
class MarkedPoint:
    """Pixel location of a player or ball in the camera image."""

    x: float
    y: float
    label: str
    kind: str = "player"  # "player" or "ball"


@dataclass(frozen=True)
class ProjectedPoint:
    """Player or ball projected onto the tactical diagram and real-world meters."""

    label: str
    kind: str
    src_x: float
    src_y: float
    tac_x: float
    tac_y: float
    x_m: float
    y_m: float


@dataclass
class CourtResult:
    """Full output from court line detection, homography warping, and projection."""

    image_path: Path
    court_type: str
    detection_method: str
    detected_corners: np.ndarray  # (4, 2) float32 [TL, TR, BR, BL]
    homography: np.ndarray
    projected_points: list[ProjectedPoint] = field(default_factory=list)
    debug_stages: dict[str, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert court analysis into a JSON-serializable dictionary."""
        return {
            "image": self.image_path.name,
            "court_type": self.court_type,
            "detection_method": self.detection_method,
            "detected_corners": [
                [round(float(x), 1), round(float(y), 1)] for x, y in self.detected_corners
            ],
            "projected_points": [
                {
                    "label": p.label,
                    "kind": p.kind,
                    "src_px": [round(float(p.src_x), 1), round(float(p.src_y), 1)],
                    "tac_px": [round(float(p.tac_x), 1), round(float(p.tac_y), 1)],
                    "court_m": [round(float(p.x_m), 2), round(float(p.y_m), 2)],
                }
                for p in self.projected_points
            ],
        }


def draw_court_template(court_type: str) -> np.ndarray:
    """Render a crisp top-down tactical diagram for 'futsal', 'basketball', or 'tennis'."""
    tpl = COURT_TEMPLATES[court_type]
    w, h = tpl.canvas_w, tpl.canvas_h
    x0, y0 = tpl.pad, tpl.pad
    x1, y1 = w - tpl.pad, h - tpl.pad
    white = (242, 244, 246)
    lw = 3

    if court_type == "futsal":
        canvas = np.full((h, w, 3), (48, 112, 52), dtype=np.uint8)
        # Subtle alternating pitch mowing stripes
        stripe_w = (x1 - x0) // 10
        for i in range(0, 10, 2):
            sx0 = x0 + i * stripe_w
            cv2.rectangle(canvas, (sx0, y0), (min(x1, sx0 + stripe_w), y1), (56, 126, 60), -1)

        cv2.rectangle(canvas, (x0, y0), (x1, y1), white, lw, cv2.LINE_AA)
        mid_x, mid_y = (x0 + x1) // 2, (y0 + y1) // 2
        cv2.line(canvas, (mid_x, y0), (mid_x, y1), white, lw, cv2.LINE_AA)
        r_center = int(round(3.0 * (x1 - x0) / tpl.width_m))
        cv2.circle(canvas, (mid_x, mid_y), r_center, white, lw, cv2.LINE_AA)
        cv2.circle(canvas, (mid_x, mid_y), 5, white, -1, cv2.LINE_AA)

        # Penalty arcs (6m) & goal boxes
        r_pen = int(round(6.0 * (x1 - x0) / tpl.width_m))
        cv2.ellipse(canvas, (x0, mid_y), (r_pen, r_pen), 0, -90, 90, white, lw, cv2.LINE_AA)
        cv2.ellipse(canvas, (x1, mid_y), (r_pen, r_pen), 0, 90, 270, white, lw, cv2.LINE_AA)
        gh = int(round(1.5 * (y1 - y0) / tpl.length_m))
        cv2.rectangle(canvas, (x0 - 16, mid_y - gh), (x0, mid_y + gh), white, 2)
        cv2.rectangle(canvas, (x1, mid_y - gh), (x1 + 16, mid_y + gh), white, 2)
        return canvas

    if court_type == "basketball":
        canvas = np.full((h, w, 3), (125, 165, 205), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (w, h), (52, 62, 78), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (116, 164, 212), -1)
        # Subtle plank bands
        for py in range(y0, y1, 24):
            cv2.line(canvas, (x0, py), (x1, py), (108, 154, 202), 1)

        mid_x, mid_y = (x0 + x1) // 2, (y0 + y1) // 2
        ppm_x = (x1 - x0) / tpl.width_m
        ppm_y = (y1 - y0) / tpl.length_m

        # Painted keys
        key_w = int(round(5.8 * ppm_x))
        key_h = int(round(4.9 * ppm_y))
        cv2.rectangle(canvas, (x0, mid_y - key_h // 2), (x0 + key_w, mid_y + key_h // 2), (138, 86, 48), -1)
        cv2.rectangle(canvas, (x1 - key_w, mid_y - key_h // 2), (x1, mid_y + key_h // 2), (138, 86, 48), -1)

        cv2.rectangle(canvas, (x0, y0), (x1, y1), white, lw, cv2.LINE_AA)
        cv2.line(canvas, (mid_x, y0), (mid_x, y1), white, lw, cv2.LINE_AA)
        r_mid = int(round(1.8 * ppm_x))
        cv2.circle(canvas, (mid_x, mid_y), r_mid, white, lw, cv2.LINE_AA)

        cv2.rectangle(canvas, (x0, mid_y - key_h // 2), (x0 + key_w, mid_y + key_h // 2), white, lw, cv2.LINE_AA)
        cv2.rectangle(canvas, (x1 - key_w, mid_y - key_h // 2), (x1, mid_y + key_h // 2), white, lw, cv2.LINE_AA)
        cv2.circle(canvas, (x0 + key_w, mid_y), r_mid, white, lw, cv2.LINE_AA)
        cv2.circle(canvas, (x1 - key_w, mid_y), r_mid, white, lw, cv2.LINE_AA)

        # 3-point arcs
        hoop_off = int(round(1.575 * ppm_x))
        r_3pt = int(round(6.75 * ppm_x))
        cv2.ellipse(canvas, (x0 + hoop_off, mid_y), (r_3pt, r_3pt), 0, -74, 74, white, lw, cv2.LINE_AA)
        cv2.ellipse(canvas, (x1 - hoop_off, mid_y), (r_3pt, r_3pt), 0, 106, 254, white, lw, cv2.LINE_AA)
        return canvas

    if court_type == "tennis":
        canvas = np.full((h, w, 3), (58, 112, 68), dtype=np.uint8)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (156, 106, 56), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), white, lw, cv2.LINE_AA)

        ppm_x = (x1 - x0) / tpl.width_m
        ppm_y = (y1 - y0) / tpl.length_m
        singles_off = int(round(1.37 * ppm_x))
        sx0, sx1 = x0 + singles_off, x1 - singles_off
        cv2.line(canvas, (sx0, y0), (sx0, y1), white, lw, cv2.LINE_AA)
        cv2.line(canvas, (sx1, y0), (sx1, y1), white, lw, cv2.LINE_AA)

        mid_x, mid_y = (x0 + x1) // 2, (y0 + y1) // 2
        svc_off = int(round(6.40 * ppm_y))
        sy0, sy1 = mid_y - svc_off, mid_y + svc_off
        cv2.line(canvas, (sx0, sy0), (sx1, sy0), white, lw, cv2.LINE_AA)
        cv2.line(canvas, (sx0, sy1), (sx1, sy1), white, lw, cv2.LINE_AA)
        cv2.line(canvas, (mid_x, sy0), (mid_x, sy1), white, lw, cv2.LINE_AA)
        # Net line across doubles sidelines
        cv2.line(canvas, (x0 - 14, mid_y), (x1 + 14, mid_y), (210, 215, 220), 4, cv2.LINE_AA)
        return canvas

    raise ValueError(f"Unsupported court type: {court_type}")


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) points into [TL, TR, BR, BL]."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = arr.sum(axis=1)
    d = np.diff(arr, axis=1).ravel()
    idx_tl, idx_br = int(np.argmin(s)), int(np.argmax(s))
    idx_tr, idx_bl = int(np.argmin(d)), int(np.argmax(d))
    if len({idx_tl, idx_tr, idx_br, idx_bl}) == 4:
        return np.array(
            [arr[idx_tl], arr[idx_tr], arr[idx_br], arr[idx_bl]], dtype=np.float32
        )
    center = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - center[1], arr[:, 0] - center[0])
    ordered = arr[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def segment_court_lines(work_bgr: np.ndarray) -> np.ndarray:
    """Segment bright narrow court markings via morphological Top-Hat + HSV + Canny."""
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    tophat_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_k)

    th_val = max(16, int(np.percentile(tophat, 93)))
    tophat_mask = (tophat >= th_val).astype(np.uint8) * 255

    hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    hsv_mask = ((hsv[:, :, 2] >= 135) & (hsv[:, :, 1] <= 105)).astype(np.uint8) * 255

    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blurred, 50, 150)

    combined = cv2.bitwise_or(
        cv2.bitwise_and(tophat_mask, hsv_mask),
        cv2.bitwise_and(edges, cv2.dilate(hsv_mask, np.ones((3, 3), np.uint8))),
    )
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(combined, cv2.MORPH_CLOSE, close_k)


def _cluster_lines(
    segments: list[tuple[float, float, float, float, float]],
    eval_fn,
    ang_tol_deg: float,
    pos_tol_px: float,
) -> list[tuple[float, float, float, float, float]]:
    """Cluster collinear segments into (nx, ny, rho, pos_val, total_len)."""
    # segments item: (nx, ny, rho, pos_val, length)
    clusters: list[dict] = []
    ang_tol = np.deg2rad(ang_tol_deg)

    for nx, ny, rho, pos_val, length in sorted(segments, key=lambda s: s[4], reverse=True):
        theta = float(np.arctan2(ny, nx))
        matched = None
        for cl in clusters:
            ang_diff = abs(theta - cl["theta"])
            if ang_diff <= ang_tol and abs(pos_val - cl["pos"]) <= pos_tol_px:
                matched = cl
                break
        if matched is None:
            clusters.append(
                {
                    "nx_sum": nx * length,
                    "ny_sum": ny * length,
                    "rho_sum": rho * length,
                    "len": length,
                    "theta": theta,
                    "pos": pos_val,
                }
            )
        else:
            matched["nx_sum"] += nx * length
            matched["ny_sum"] += ny * length
            matched["rho_sum"] += rho * length
            matched["len"] += length
            nx_avg = matched["nx_sum"] / matched["len"]
            ny_avg = matched["ny_sum"] / matched["len"]
            norm = max(float(np.hypot(nx_avg, ny_avg)), 1e-6)
            nx_u, ny_u = nx_avg / norm, ny_avg / norm
            rho_u = matched["rho_sum"] / (matched["len"] * norm)
            matched["theta"] = float(np.arctan2(ny_u, nx_u))
            matched["pos"] = eval_fn(nx_u, ny_u, rho_u)

    result = []
    for cl in clusters:
        nx_avg = cl["nx_sum"] / cl["len"]
        ny_avg = cl["ny_sum"] / cl["len"]
        norm = max(float(np.hypot(nx_avg, ny_avg)), 1e-6)
        nx_u, ny_u = nx_avg / norm, ny_avg / norm
        rho_u = cl["rho_sum"] / (cl["len"] * norm)
        result.append((nx_u, ny_u, rho_u, eval_fn(nx_u, ny_u, rho_u), cl["len"]))
    return result


def _intersect(l1: tuple[float, float, float], l2: tuple[float, float, float]) -> Optional[tuple[float, float]]:
    nx1, ny1, r1 = l1
    nx2, ny2, r2 = l2
    mat = np.array([[nx1, ny1], [nx2, ny2]], dtype=np.float64)
    if abs(float(np.linalg.det(mat))) < 1e-4:
        return None
    x, y = np.linalg.solve(mat, np.array([r1, r2], dtype=np.float64))
    return float(x), float(y)


def detect_court_lines_and_corners(
    work_bgr: np.ndarray, line_mask: np.ndarray
) -> tuple[Optional[np.ndarray], np.ndarray, str]:
    """Detect outer 4 court corners by matching Hough segments to court boundary families."""
    h, w = work_bgr.shape[:2]
    vis = cv2.cvtColor(line_mask, cv2.COLOR_GRAY2BGR)

    segs = cv2.HoughLinesP(
        line_mask,
        1.0,
        np.pi / 180.0,
        threshold=55,
        minLineLength=max(45, int(0.06 * w)),
        maxLineGap=25,
    )
    if segs is None:
        return None, vis, "none"

    horiz_raw: list[tuple[float, float, float, float, float]] = []
    side_raw: list[tuple[float, float, float, float, float, float]] = []
    x_center = 0.5 * w

    for x1, y1, x2, y2 in segs[:, 0, :]:
        cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 140, 255), 1, cv2.LINE_AA)
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 20.0:
            continue

        # Normal vector perpendicular to segment
        nx, ny = -dy / length, dx / length
        theta_mod = float(np.arctan2(ny, nx) % np.pi)
        ang_from_horiz = abs(theta_mod - np.pi / 2.0)
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        if ang_from_horiz <= np.deg2rad(22.0):
            if my < 0.12 * h or my > 0.98 * h:
                continue
            if ny < 0:
                nx, ny = -nx, -ny
            rho = nx * mx + ny * my
            y_at_c = (rho - nx * x_center) / max(ny, 1e-5)
            horiz_raw.append((nx, ny, rho, y_at_c, length))
        else:
            if nx < 0:
                nx, ny = -nx, -ny
            rho = nx * mx + ny * my
            side_raw.append((nx, ny, rho, my, length))

    horiz_clusters = _cluster_lines(
        horiz_raw,
        eval_fn=lambda nx, ny, r: (r - nx * x_center) / max(ny, 1e-5),
        ang_tol_deg=6.0,
        pos_tol_px=14.0,
    )
    max_h_len = max((c[4] for c in horiz_clusters), default=0.0)
    h_thresh = max(0.18 * w, 0.25 * max_h_len)
    strong_h = [c for c in horiz_clusters if c[4] >= h_thresh]
    if len(strong_h) < 2:
        return None, vis, "hough-failed"

    strong_h.sort(key=lambda c: c[3])
    top_line = strong_h[0]
    bot_line = strong_h[-1]
    if (bot_line[3] - top_line[3]) < 0.22 * h:
        return None, vis, "hough-failed"

    y_top, y_bot = top_line[3], bot_line[3]
    y_mid = 0.5 * (y_top + y_bot)

    side_filtered = []
    for nx, ny, rho, my, length in side_raw:
        if (y_top - 25.0) <= my <= (y_bot + 25.0):
            x_at_mid = (rho - ny * y_mid) / max(nx, 1e-5)
            side_filtered.append((nx, ny, rho, x_at_mid, length))

    side_clusters = _cluster_lines(
        side_filtered,
        eval_fn=lambda nx, ny, r: (r - ny * y_mid) / max(nx, 1e-5),
        ang_tol_deg=7.0,
        pos_tol_px=18.0,
    )
    max_s_len = max((c[4] for c in side_clusters), default=0.0)
    s_thresh = max(0.18 * h, 0.50 * max_s_len)
    strong_s = [c for c in side_clusters if c[4] >= s_thresh]
    if len(strong_s) < 2:
        return None, vis, "hough-failed"

    strong_s.sort(key=lambda c: c[3])
    left_line = strong_s[0]
    right_line = strong_s[-1]
    if (right_line[3] - left_line[3]) < 0.25 * w:
        return None, vis, "hough-failed"

    corners = []
    for hl in (top_line[:3], bot_line[:3]):
        for sl in (left_line[:3], right_line[:3]):
            pt = _intersect(hl, sl)
            if pt is not None:
                corners.append(pt)

    if len(corners) != 4:
        return None, vis, "hough-failed"

    quad = order_corners(np.array(corners, dtype=np.float32))
    if not cv2.isContourConvex(quad):
        return None, vis, "hough-failed"

    if (
        np.any(quad[:, 0] < -0.15 * w)
        or np.any(quad[:, 0] > 1.15 * w)
        or np.any(quad[:, 1] < -0.10 * h)
        or np.any(quad[:, 1] > 1.10 * h)
    ):
        return None, vis, "hough-failed"

    if float(cv2.contourArea(quad)) < 0.10 * float(w * h):
        return None, vis, "hough-failed"

    # Draw matched outer boundary lines cleanly onto Hough visualization
    for line in (top_line, bot_line, left_line, right_line):
        nx, ny, rho = line[:3]
        x0, y0 = nx * rho, ny * rho
        dx, dy = -ny, nx
        p1 = (int(round(x0 - 2000 * dx)), int(round(y0 - 2000 * dy)))
        p2 = (int(round(x0 + 2000 * dx)), int(round(y0 + 2000 * dy)))
        cv2.line(vis, p1, p2, (60, 230, 90), 2, cv2.LINE_AA)

    return quad, vis, "hough-template"


def _parse_meta_points(raw_list: list[dict]) -> list[MarkedPoint]:
    return [
        MarkedPoint(
            x=float(p["x"]),
            y=float(p["y"]),
            label=str(p.get("label", f"P{idx}")),
            kind=str(p.get("kind", "player")),
        )
        for idx, p in enumerate(raw_list, start=1)
    ]


def analyze_court(
    image_path: Path | str,
    court_type: Optional[str] = None,
    points: Optional[list[MarkedPoint]] = None,
) -> CourtResult:
    """Detect court boundary lines, compute homography, warp top-down, and project points."""
    path = Path(image_path)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Unable to read court image: {path}")

    meta: dict = {}
    meta_path = path.with_suffix(".meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    chosen_court = (court_type or meta.get("court_type") or "futsal").lower()
    if chosen_court not in COURT_TEMPLATES:
        raise ValueError(f"Unsupported court type: {chosen_court}")
    tpl = COURT_TEMPLATES[chosen_court]

    h, w = image.shape[:2]
    scale = 1280.0 / float(w) if w > 1280 else 1.0
    work = (
        cv2.resize(image, (1280, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image.copy()
    )

    line_mask = segment_court_lines(work)
    quad_work, hough_vis, method = detect_court_lines_and_corners(work, line_mask)

    if quad_work is not None:
        corners = order_corners(quad_work / scale)
    elif "corners" in meta:
        corners = order_corners(np.array(meta["corners"], dtype=np.float32))
        method = "meta-fallback"
    else:
        raise ValueError(f"Failed to detect outer court boundary lines in {path.name}.")

    H = cv2.getPerspectiveTransform(corners, tpl.corners_px)
    warped_topdown = cv2.warpPerspective(
        image, H, (tpl.canvas_w, tpl.canvas_h), flags=cv2.INTER_CUBIC
    )

    mark_list = list(points) if points is not None else _parse_meta_points(meta.get("points", []))
    projected: list[ProjectedPoint] = []
    if mark_list:
        src_pts = np.array([[[p.x, p.y]] for p in mark_list], dtype=np.float64)
        dst_pts = cv2.perspectiveTransform(src_pts, H).reshape(-1, 2)
        for mp, (tx, ty) in zip(mark_list, dst_pts):
            xm, ym = tpl.px_to_meters(float(tx), float(ty))
            projected.append(
                ProjectedPoint(
                    label=mp.label,
                    kind=mp.kind,
                    src_x=mp.x,
                    src_y=mp.y,
                    tac_x=float(tx),
                    tac_y=float(ty),
                    x_m=xm,
                    y_m=ym,
                )
            )

    tactical_canvas = draw_court_template(chosen_court)
    broadcast_overlay = image.copy()
    pts_int = np.int32(np.round(corners))
    cv2.polylines(broadcast_overlay, [pts_int], True, (60, 230, 90), 3, cv2.LINE_AA)
    for tag, (cx, cy) in zip(("TL", "TR", "BR", "BL"), pts_int):
        cv2.circle(broadcast_overlay, (int(cx), int(cy)), 9, (0, 200, 255), -1, cv2.LINE_AA)
        cv2.putText(
            broadcast_overlay,
            tag,
            (int(cx) + 10, max(24, int(cy) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )

    for p in projected:
        pin_col = (0, 215, 255) if p.kind == "ball" else (45, 75, 245)
        r_src = max(8, int(round(w * 0.008)))
        cv2.circle(broadcast_overlay, (int(round(p.src_x)), int(round(p.src_y))), r_src, pin_col, -1, cv2.LINE_AA)
        cv2.circle(broadcast_overlay, (int(round(p.src_x)), int(round(p.src_y))), r_src, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            broadcast_overlay,
            p.label,
            (int(round(p.src_x)) + r_src + 4, int(round(p.src_y)) + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            pin_col,
            2,
            cv2.LINE_AA,
        )

        tx, ty = int(round(p.tac_x)), int(round(p.tac_y))
        cv2.circle(tactical_canvas, (tx, ty), 10, pin_col, -1, cv2.LINE_AA)
        cv2.circle(tactical_canvas, (tx, ty), 10, (255, 255, 255), 2, cv2.LINE_AA)
        coord_txt = f"{p.label} ({p.x_m:.1f},{p.y_m:.1f}m)"
        cv2.putText(
            tactical_canvas,
            coord_txt,
            (max(8, min(tpl.canvas_w - 175, tx + 12)), max(22, min(tpl.canvas_h - 10, ty + 5))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    result = CourtResult(
        image_path=path,
        court_type=chosen_court,
        detection_method=method,
        detected_corners=corners,
        homography=H,
        projected_points=projected,
        debug_stages={
            "line_mask": cv2.cvtColor(line_mask, cv2.COLOR_GRAY2BGR),
            "hough_lines": hough_vis,
            "broadcast": broadcast_overlay,
            "warped_topdown": warped_topdown,
            "tactical": tactical_canvas,
        },
    )
    return result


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


def render_tactical_comparison(result: CourtResult) -> np.ndarray:
    """Render side-by-side Broadcast View vs Top-Down Tactical Diagram."""
    panel_w, panel_h = 620, 480
    left = _letterbox_to_box(result.debug_stages["broadcast"], panel_w, panel_h)
    right = _letterbox_to_box(result.debug_stages["tactical"], panel_w, panel_h)

    lhdr = np.full((34, panel_w, 3), (22, 24, 28), dtype=np.uint8)
    rhdr = np.full((34, panel_w, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(lhdr, "Broadcast View + Detected Court", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(rhdr, f"Top-Down Tactical View ({result.court_type})", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (80, 225, 130), 1, cv2.LINE_AA)

    body = np.hstack([np.vstack([lhdr, left]), np.vstack([rhdr, right])])
    banner = np.full((40, body.shape[1], 3), (16, 18, 22), dtype=np.uint8)
    banner_txt = (
        f"{result.image_path.name}  |  Court: {result.court_type}  |  "
        f"Method: {result.detection_method}  |  Projected Points: {len(result.projected_points)}"
    )
    cv2.putText(banner, banner_txt, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 242, 245), 1, cv2.LINE_AA)
    return np.vstack([banner, body])


def render_pipeline_visual(result: CourtResult) -> np.ndarray:
    """Render 2x2 pipeline grid with stacked dark headers."""
    panel_w, panel_h = 620, 460
    panels = [
        ("1. White-Line Segmentation", result.debug_stages["line_mask"]),
        ("2. Hough Lines & Outer Boundaries", result.debug_stages["hough_lines"]),
        ("3. Warped Broadcast Top-Down", result.debug_stages["warped_topdown"]),
        ("4. Top-Down Tactical Diagram", result.debug_stages["tactical"]),
    ]
    styled = []
    for title, img in panels:
        box = _letterbox_to_box(img, panel_w, panel_h)
        hdr = np.full((34, panel_w, 3), (22, 24, 28), dtype=np.uint8)
        cv2.putText(hdr, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 242, 245), 1, cv2.LINE_AA)
        styled.append(np.vstack([hdr, box]))
    return np.vstack([np.hstack([styled[0], styled[1]]), np.hstack([styled[2], styled[3]])])
