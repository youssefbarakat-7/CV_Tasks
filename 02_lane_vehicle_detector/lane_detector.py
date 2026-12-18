"""
Classical Explainable Ring-Road Lane & Vehicle-Edge Detector
==============================================================

Auditable, deterministic computer-vision pipeline (no CNNs / black boxes):
  1. Auto Day/Night classification + CLAHE contrast enhancement for night clips.
  2. Color-boosted grayscale (HLS white/yellow marking cues) + Gaussian blur + Canny.
  3. Trapezoidal road ROI mask -> cv2.HoughLinesP segment extraction.
  4. Slope-based left/right lane separation, outlier rejection, weighted line fit.
  5. Temporal EMA smoothing + brief hold-over across dashed-lane gaps.
  6. Classical vehicle-edge detector (Sobel H+V density + night tail-light cue,
     with detected lane ribbons masked out so lane paint never triggers boxes).
  7. Stretch goals: real-time Lane-Departure Warning (lateral offset in meters)
     and Day vs. Night quantitative robustness telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

STANDARD_LANE_WIDTH_M = 3.7


@dataclass
class LaneLine:
    """Single fitted lane boundary extrapolated between y_bottom and y_top."""

    side: str  # "left" or "right"
    x_bottom: float
    y_bottom: int
    x_top: float
    y_top: int
    slope: float
    segment_count: int = 0
    confidence: float = 0.0
    is_interpolated: bool = False

    def x_at_y(self, y: float) -> float:
        if self.y_bottom == self.y_top:
            return self.x_bottom
        t = (y - self.y_bottom) / float(self.y_top - self.y_bottom)
        return self.x_bottom + t * (self.x_top - self.x_bottom)

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "x_bottom": round(float(self.x_bottom), 2),
            "y_bottom": int(self.y_bottom),
            "x_top": round(float(self.x_top), 2),
            "y_top": int(self.y_top),
            "slope": round(float(self.slope), 4),
            "segment_count": int(self.segment_count),
            "confidence": round(float(self.confidence), 3),
            "is_interpolated": bool(self.is_interpolated),
        }


@dataclass
class VehicleBox:
    """Detected vehicle edge cluster ahead on the roadway."""

    x: int
    y: int
    w: int
    h: int
    score: float
    in_ego_lane: bool
    proximity: str  # "CLOSE", "MEDIUM", "FAR"

    @property
    def center_x(self) -> float:
        return self.x + 0.5 * self.w

    @property
    def bottom_y(self) -> int:
        return self.y + self.h

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [int(self.x), int(self.y), int(self.w), int(self.h)],
            "score": round(float(self.score), 3),
            "in_ego_lane": bool(self.in_ego_lane),
            "proximity": self.proximity,
        }


@dataclass
class FrameResult:
    """Full per-frame lane, departure, and vehicle-edge detection output."""

    frame_idx: int
    lighting: str  # "day" or "night"
    mean_luma: float
    left_lane: LaneLine | None
    right_lane: LaneLine | None
    both_lanes_detected: bool
    lane_center_px: float | None
    lane_width_px: float | None
    lateral_offset_px: float | None
    lateral_offset_m: float | None
    departure_status: str  # "CENTERED", "LEFT_DEPARTURE", "RIGHT_DEPARTURE", "UNKNOWN"
    vehicles: list[VehicleBox] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": int(self.frame_idx),
            "lighting": self.lighting,
            "mean_luma": round(float(self.mean_luma), 2),
            "both_lanes_detected": bool(self.both_lanes_detected),
            "left_lane": self.left_lane.to_dict() if self.left_lane else None,
            "right_lane": self.right_lane.to_dict() if self.right_lane else None,
            "lane_center_px": (
                round(float(self.lane_center_px), 2)
                if self.lane_center_px is not None
                else None
            ),
            "lane_width_px": (
                round(float(self.lane_width_px), 2)
                if self.lane_width_px is not None
                else None
            ),
            "lateral_offset_px": (
                round(float(self.lateral_offset_px), 2)
                if self.lateral_offset_px is not None
                else None
            ),
            "lateral_offset_m": (
                round(float(self.lateral_offset_m), 3)
                if self.lateral_offset_m is not None
                else None
            ),
            "departure_status": self.departure_status,
            "vehicles": [v.to_dict() for v in self.vehicles],
        }


@dataclass
class ClipSummary:
    """Aggregate clip-level metrics for Day vs. Night robustness reporting."""

    name: str
    media_type: str  # "video" or "image"
    lighting_majority: str
    total_frames: int
    width: int
    height: int
    fps: float
    mean_luma: float
    both_lanes_rate_pct: float
    left_lane_rate_pct: float
    right_lane_rate_pct: float
    interpolated_frame_rate_pct: float
    departure_rate_pct: float
    departure_events: int
    lane_jitter_px: float
    vehicle_frame_rate_pct: float
    ego_lane_vehicle_frames: int
    avg_vehicles_per_frame: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "media_type": self.media_type,
            "lighting_majority": self.lighting_majority,
            "total_frames": int(self.total_frames),
            "width": int(self.width),
            "height": int(self.height),
            "fps": round(float(self.fps), 2),
            "mean_luma": round(float(self.mean_luma), 2),
            "both_lanes_rate_pct": round(float(self.both_lanes_rate_pct), 2),
            "left_lane_rate_pct": round(float(self.left_lane_rate_pct), 2),
            "right_lane_rate_pct": round(float(self.right_lane_rate_pct), 2),
            "interpolated_frame_rate_pct": round(
                float(self.interpolated_frame_rate_pct), 2
            ),
            "departure_rate_pct": round(float(self.departure_rate_pct), 2),
            "departure_events": int(self.departure_events),
            "lane_jitter_px": round(float(self.lane_jitter_px), 2),
            "vehicle_frame_rate_pct": round(float(self.vehicle_frame_rate_pct), 2),
            "ego_lane_vehicle_frames": int(self.ego_lane_vehicle_frames),
            "avg_vehicles_per_frame": round(float(self.avg_vehicles_per_frame), 2),
        }


def _header_bar(width: int, title: str) -> np.ndarray:
    """Create a 34px stacked dark header bar so labels never occlude image edges."""
    bar = np.full((34, width, 3), (26, 28, 34), dtype=np.uint8)
    cv2.putText(
        bar,
        title,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return bar


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(max(union, 1))


class LaneVehicleDetector:
    """
    Stateful classical lane-marking and vehicle-edge detector with temporal smoothing.

    Processing operates on a normalized internal canvas (height scaled to 540 px when
    larger inputs such as 1080p arrive) and rescales fitted coordinates cleanly back
    to the caller's native frame resolution so Hough and Sobel kernels remain invariant.
    """

    WORK_HEIGHT = 540

    def __init__(
        self,
        alpha: float = 0.35,
        departure_thresh_m: float = 0.45,
        lighting_mode: str = "auto",
        max_hold_frames: int = 6,
    ) -> None:
        if not 0.05 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0.05, 1.0]")
        self.alpha = float(alpha)
        self.departure_thresh_m = float(departure_thresh_m)
        self.lighting_mode = lighting_mode
        self.max_hold_frames = int(max_hold_frames)
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.reset()

    def reset(self) -> None:
        """Clear temporal lane and vehicle history between independent clips."""
        self._frame_count = 0
        self._smooth_lanes: dict[str, tuple[float, float]] = {}
        self._missed_frames: dict[str, int] = {"left": 0, "right": 0}
        self._last_lane_objs: dict[str, LaneLine | None] = {
            "left": None,
            "right": None,
        }
        self._vehicle_tracks: list[tuple[tuple[int, int, int, int], float, int]] = []

    def classify_lighting(self, bgr: np.ndarray) -> tuple[str, float]:
        """Classify day vs. night from scene luminance (excludes extreme sky/hood)."""
        h, _ = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        band = gray[int(0.18 * h) : int(0.88 * h), :]
        mean_luma = float(np.mean(band))
        if self.lighting_mode in ("day", "night"):
            return self.lighting_mode, mean_luma
        return ("night" if mean_luma < 72.0 else "day"), mean_luma

    def _preprocess_frame(
        self, work_bgr: np.ndarray, lighting: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (enhanced_bgr, gray_boosted, lane_color_mask, edges_canny).
        For night scenes, apply CLAHE on LAB L-channel before thresholding and Canny.
        """
        if lighting == "night":
            lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = self._clahe.apply(l_ch)
            enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        else:
            enhanced = work_bgr

        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        hls = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HLS)

        if lighting == "night":
            # Relaxed brightness threshold in low-light headlight cones
            white_mask = cv2.inRange(hls, (0, 145, 0), (180, 255, 110))
            yellow_mask = cv2.inRange(hsv, (12, 65, 95), (38, 255, 255))
            canny_lo, canny_hi = 35, 110
        else:
            white_mask = cv2.inRange(hls, (0, 192, 0), (180, 255, 110))
            yellow_mask = cv2.inRange(hsv, (14, 80, 115), (36, 255, 255))
            canny_lo, canny_hi = 50, 150

        lane_color_mask = cv2.bitwise_or(white_mask, yellow_mask)
        lane_color_mask = cv2.dilate(
            lane_color_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )

        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        boosted = np.clip(
            gray.astype(np.float32) + 0.35 * lane_color_mask.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)
        blurred = cv2.GaussianBlur(boosted, (5, 5), 0)
        edges = cv2.Canny(blurred, canny_lo, canny_hi)
        return enhanced, boosted, lane_color_mask, edges

    @staticmethod
    def _trapezoid_roi_points(w: int, h: int) -> np.ndarray:
        """Standard dashcam road trapezoid excluding sky, barriers, and car hood."""
        pts = np.array(
            [
                [
                    (int(0.05 * w), int(0.97 * h)),
                    (int(0.41 * w), int(0.61 * h)),
                    (int(0.59 * w), int(0.61 * h)),
                    (int(0.95 * w), int(0.97 * h)),
                ]
            ],
            dtype=np.int32,
        )
        return pts

    def _fit_lane_side(
        self,
        side: str,
        segments: list[tuple[int, int, int, int, float, float]],
        lane_color_mask: np.ndarray,
        y_bottom: int,
        y_top: int,
    ) -> tuple[float, float, int, float] | None:
        """
        Robust length-and-color weighted fit x = a*y + b for one lane side.
        Returns (x_bottom, x_top, segment_count, confidence) or None.
        """
        if not segments:
            return None

        slopes = np.array([s[4] for s in segments], dtype=np.float64)
        lengths = np.array([s[5] for s in segments], dtype=np.float64)

        # Weighted median slope rejection keeps curves/guardrails from pulling the line
        order = np.argsort(slopes)
        cum_w = np.cumsum(lengths[order])
        med_slope = float(slopes[order][np.searchsorted(cum_w, 0.5 * cum_w[-1])])

        prior = self._smooth_lanes.get(side)
        prior_slope = None
        if prior is not None and self._missed_frames[side] < 4:
            dx_p = prior[1] - prior[0]
            dy_p = float(y_top - y_bottom)
            if abs(dx_p) > 1e-3:
                prior_slope = dy_p / dx_p

        kept: list[tuple[int, int, int, int, float, float, float]] = []
        h_mask, w_mask = lane_color_mask.shape[:2]
        for x1, y1, x2, y2, m, length in segments:
            if abs(m - med_slope) > 0.35:
                continue
            if prior_slope is not None and abs(m - prior_slope) > 0.45:
                continue

            # Sample 7 points along segment to test overlap with white/yellow paint mask
            ts = np.linspace(0.0, 1.0, 7)
            xs = np.clip((x1 + ts * (x2 - x1)).astype(int), 0, w_mask - 1)
            ys = np.clip((y1 + ts * (y2 - y1)).astype(int), 0, h_mask - 1)
            paint_ratio = float(np.mean(lane_color_mask[ys, xs] > 0))
            color_w = 2.2 if paint_ratio >= 0.30 else 0.9
            kept.append((x1, y1, x2, y2, m, length, color_w))

        if not kept:
            kept = [(*s, 1.0) for s in segments if abs(s[4] - med_slope) <= 0.45]
        if not kept:
            return None

        ys_pts: list[float] = []
        xs_pts: list[float] = []
        ws_pts: list[float] = []
        total_len = 0.0
        for x1, y1, x2, y2, _, length, color_w in kept:
            w_seg = (length ** 1.35) * color_w
            xs_pts.extend([float(x1), float(x2)])
            ys_pts.extend([float(y1), float(y2)])
            ws_pts.extend([w_seg, w_seg])
            total_len += length

        ys_arr = np.asarray(ys_pts, dtype=np.float64)
        xs_arr = np.asarray(xs_pts, dtype=np.float64)
        ws_arr = np.asarray(ws_pts, dtype=np.float64)

        w_sum = float(np.sum(ws_arr))
        if w_sum <= 1e-6:
            return None

        y_mean = float(np.sum(ws_arr * ys_arr) / w_sum)
        x_mean = float(np.sum(ws_arr * xs_arr) / w_sum)
        denom = float(np.sum(ws_arr * (ys_arr - y_mean) ** 2))
        if denom <= 1e-4:
            return None

        a = float(np.sum(ws_arr * (ys_arr - y_mean) * (xs_arr - x_mean)) / denom)
        b = x_mean - a * y_mean

        x_bot = a * y_bottom + b
        x_top = a * y_top + b
        conf = min(1.0, total_len / 240.0)
        return float(x_bot), float(x_top), len(kept), float(conf)

    def _apply_temporal_smoothing(
        self,
        side: str,
        raw_fit: tuple[float, float, int, float] | None,
        y_bottom: int,
        y_top: int,
    ) -> LaneLine | None:
        if raw_fit is not None:
            x_bot, x_top, seg_cnt, conf = raw_fit
            if side in self._smooth_lanes:
                prev_bot, prev_top = self._smooth_lanes[side]
                # Guard against wild single-frame jumps
                if abs(x_bot - prev_bot) > 160 and self._missed_frames[side] < 3:
                    x_bot = prev_bot + np.sign(x_bot - prev_bot) * 60.0
                    x_top = prev_top + np.sign(x_top - prev_top) * 40.0
                x_bot = self.alpha * x_bot + (1.0 - self.alpha) * prev_bot
                x_top = self.alpha * x_top + (1.0 - self.alpha) * prev_top

            self._smooth_lanes[side] = (x_bot, x_top)
            self._missed_frames[side] = 0
            dx = x_top - x_bot
            slope = (y_top - y_bottom) / dx if abs(dx) > 1e-3 else 999.0
            line = LaneLine(
                side=side,
                x_bottom=x_bot,
                y_bottom=y_bottom,
                x_top=x_top,
                y_top=y_top,
                slope=slope,
                segment_count=seg_cnt,
                confidence=conf,
                is_interpolated=False,
            )
            self._last_lane_objs[side] = line
            return line

        # Brief hold-over across dashed gaps
        self._missed_frames[side] += 1
        prev = self._last_lane_objs.get(side)
        if prev is not None and self._missed_frames[side] <= self.max_hold_frames:
            return LaneLine(
                side=side,
                x_bottom=prev.x_bottom,
                y_bottom=prev.y_bottom,
                x_top=prev.x_top,
                y_top=prev.y_top,
                slope=prev.slope,
                segment_count=0,
                confidence=max(0.1, prev.confidence * 0.75),
                is_interpolated=True,
            )

        if self._missed_frames[side] > self.max_hold_frames:
            self._smooth_lanes.pop(side, None)
            self._last_lane_objs[side] = None
        return None

    def _detect_vehicles(
        self,
        enhanced_bgr: np.ndarray,
        lighting: str,
        left_lane: LaneLine | None,
        right_lane: LaneLine | None,
        is_video: bool,
    ) -> tuple[list[VehicleBox], np.ndarray]:
        """
        Classical vehicle-edge detector operating on the mid-field roadway corridor.
        Masks out ribbons around detected lane lines so dashed markings cannot fire.
        Returns (vehicles, vehicle_edge_mask_vis).
        """
        h, w = enhanced_bgr.shape[:2]
        gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Cars have strong horizontal bumper/trunk edges AND vertical side edges
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        abs_x = np.abs(gx)
        abs_y = np.abs(gy)
        combined = 0.58 * abs_y + 0.42 * abs_x

        thresh_val = 42.0 if lighting == "day" else 34.0
        edge_bin = (combined >= thresh_val).astype(np.uint8) * 255

        # Night red tail-light cue helps catch dark vehicles whose body blends into night sky
        if lighting == "night":
            hsv = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2HSV)
            r1 = cv2.inRange(hsv, (0, 110, 110), (12, 255, 255))
            r2 = cv2.inRange(hsv, (165, 110, 110), (180, 255, 255))
            tail_lights = cv2.dilate(
                cv2.bitwise_or(r1, r2),
                cv2.getStructuringElement(cv2.MORPH_RECT, (23, 7)),
            )
            edge_bin = cv2.bitwise_or(edge_bin, tail_lights)

        # Trapezoidal roadway search corridor (stays strictly below horizon & inside road width)
        corridor = np.zeros((h, w), dtype=np.uint8)
        veh_poly = np.array(
            [
                [
                    (int(0.11 * w), int(0.89 * h)),
                    (int(0.28 * w), int(0.592 * h)),
                    (int(0.72 * w), int(0.592 * h)),
                    (int(0.89 * w), int(0.89 * h)),
                ]
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(corridor, veh_poly, 255)
        edge_bin = cv2.bitwise_and(edge_bin, corridor)

        # Mask out extrapolated lane ribbons all the way up near horizon so exposed lane tips cannot trigger boxes
        ribbon_mask = np.full((h, w), 255, dtype=np.uint8)
        y_horizon_mask = int(0.56 * h)
        for lane in (left_lane, right_lane):
            if lane is not None:
                cv2.line(
                    ribbon_mask,
                    (int(round(lane.x_bottom)), int(lane.y_bottom)),
                    (int(round(lane.x_at_y(y_horizon_mask))), y_horizon_mask),
                    0,
                    thickness=24,
                )
        edge_bin = cv2.bitwise_and(edge_bin, ribbon_mask)

        # Connect bumper, rear window, and fender edges into solid candidate blobs
        close_k = (23, 11) if lighting == "night" else (15, 9)
        closed = cv2.morphologyEx(
            edge_bin,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, close_k),
        )
        closed = cv2.morphologyEx(
            closed,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)),
        )

        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Normalize Sobel balance check: require both horizontal & vertical energy
        candidates: list[tuple[tuple[int, int, int, int], float]] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < int(0.028 * w) or bw > int(0.38 * w):
                continue
            if bh < int(0.026 * h) or bh > int(0.32 * h):
                continue
            aspect = bw / float(max(bh, 1))
            if not (0.78 <= aspect <= 3.0):
                continue
            bot_y = y + bh
            if bot_y < int(0.605 * h) or bot_y > int(0.91 * h):
                continue

            patch_edge = edge_bin[y:bot_y, x : x + bw]
            edge_density = float(np.mean(patch_edge > 0))
            if edge_density < 0.14:
                continue

            patch_x = float(np.mean(abs_x[y:bot_y, x : x + bw]))
            patch_y = float(np.mean(abs_y[y:bot_y, x : x + bw]))
            hv_ratio = min(patch_x, patch_y) / max(patch_x, patch_y, 1e-3)
            if hv_ratio < 0.30:
                continue

            fill_ratio = cv2.contourArea(cnt) / float(max(bw * bh, 1))
            if fill_ratio < 0.32:
                continue

            # Suppress faint road surface cracks: check interior intensity contrast vs asphalt
            if lighting == "day":
                patch_gray = gray[y:bot_y, x : x + bw]
                if float(np.std(patch_gray)) < 20.0:
                    continue

            score = min(1.0, (edge_density * 1.8) * (0.5 + 0.5 * hv_ratio))
            candidates.append(((x, y, bw, bh), score))

        # Merge horizontally adjacent / nested sub-boxes belonging to the same car (common at night)
        candidates.sort(key=lambda c: c[1], reverse=True)
        merged: list[tuple[tuple[int, int, int, int], float]] = []
        for box, sc in candidates:
            bx, by, bw, bh = box
            matched = False
            for idx, (mx, my, mw, mh) in enumerate(b for b, _ in merged):
                # Same vertical band and closely spaced or overlapping horizontally
                y_overlap = min(by + bh, my + mh) - max(by, my)
                h_gap = max(mx - (bx + bw), bx - (mx + mw))
                if y_overlap > 0.35 * min(bh, mh) and h_gap < int(0.055 * w):
                    nx1 = min(bx, mx)
                    ny1 = min(by, my)
                    nx2 = max(bx + bw, mx + mw)
                    ny2 = max(by + bh, my + mh)
                    if (nx2 - nx1) <= int(0.38 * w):
                        merged[idx] = (
                            (nx1, ny1, nx2 - nx1, ny2 - ny1),
                            max(sc, merged[idx][1]),
                        )
                        matched = True
                        break
            if not matched:
                merged.append((box, sc))

        # Non-maximum suppression
        nms: list[tuple[tuple[int, int, int, int], float]] = []
        for box, sc in merged:
            if all(_iou(box, kept_box) < 0.25 for kept_box, _ in nms):
                nms.append((box, sc))
            if len(nms) >= 4:
                break

        # Lightweight temporal smoothing across consecutive video frames
        if is_video:
            updated_tracks: list[tuple[tuple[int, int, int, int], float, int]] = []
            used_old: set[int] = set()
            for box, sc in nms:
                best_idx = -1
                best_iou = 0.22
                for idx, (old_box, _, _) in enumerate(self._vehicle_tracks):
                    if idx in used_old:
                        continue
                    ov = _iou(box, old_box)
                    if ov > best_iou:
                        best_iou = ov
                        best_idx = idx
                if best_idx >= 0:
                    old_box, old_sc, hits = self._vehicle_tracks[best_idx]
                    used_old.add(best_idx)
                    sm_box = tuple(
                        int(round(0.45 * b + 0.55 * ob))
                        for b, ob in zip(box, old_box)
                    )
                    updated_tracks.append(
                        (sm_box, 0.5 * sc + 0.5 * old_sc, min(hits + 1, 10))
                    )
                else:
                    updated_tracks.append((box, sc, 1))
            self._vehicle_tracks = updated_tracks
            # On warm-up (first 2 frames) show immediately; afterward require >=2 hits
            active = [
                (box, sc)
                for box, sc, hits in self._vehicle_tracks
                if hits >= (1 if self._frame_count <= 2 else 2)
            ]
        else:
            active = nms

        vehicles: list[VehicleBox] = []
        for (vx, vy, vw, vh), sc in active:
            cx = vx + 0.5 * vw
            cy = vy + vh
            in_ego = False
            if left_lane is not None and right_lane is not None:
                lx = left_lane.x_at_y(cy)
                rx = right_lane.x_at_y(cy)
                margin = 0.08 * max(rx - lx, 40.0)
                if (lx - margin) <= cx <= (rx + margin):
                    in_ego = True
            else:
                in_ego = (0.34 * w) <= cx <= (0.66 * w)

            if cy >= int(0.77 * h) or vw >= int(0.15 * w):
                prox = "CLOSE"
            elif cy >= int(0.67 * h) or vw >= int(0.085 * w):
                prox = "MEDIUM"
            else:
                prox = "FAR"

            vehicles.append(
                VehicleBox(
                    x=vx,
                    y=vy,
                    w=vw,
                    h=vh,
                    score=sc,
                    in_ego_lane=in_ego,
                    proximity=prox,
                )
            )

        return vehicles, closed

    def process_frame(
        self,
        bgr: np.ndarray,
        is_video: bool = True,
        return_debug: bool = False,
    ) -> tuple[FrameResult, dict[str, Any] | None]:
        """Run the full explainable pipeline on a single BGR frame."""
        orig_h, orig_w = bgr.shape[:2]
        scale = orig_h / float(self.WORK_HEIGHT)
        if orig_h != self.WORK_HEIGHT:
            work_w = max(160, int(round(orig_w / scale)))
            work_bgr = cv2.resize(
                bgr, (work_w, self.WORK_HEIGHT), interpolation=cv2.INTER_AREA
            )
        else:
            work_bgr = bgr
            scale = 1.0

        wh, ww = work_bgr.shape[:2]
        lighting, mean_luma = self.classify_lighting(work_bgr)
        enhanced, boosted, lane_color_mask, edges = self._preprocess_frame(
            work_bgr, lighting
        )

        roi_poly = self._trapezoid_roi_points(ww, wh)
        roi_mask = np.zeros((wh, ww), dtype=np.uint8)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        masked_edges = cv2.bitwise_and(edges, roi_mask)

        hough_thresh = 20 if lighting == "night" else 24
        min_len = 18 if lighting == "night" else 22
        max_gap = 46 if lighting == "night" else 42
        raw_lines = cv2.HoughLinesP(
            masked_edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=hough_thresh,
            minLineLength=min_len,
            maxLineGap=max_gap,
        )

        left_segs: list[tuple[int, int, int, int, float, float]] = []
        right_segs: list[tuple[int, int, int, int, float, float]] = []
        if raw_lines is not None:
            for line in raw_lines:
                x1, y1, x2, y2 = [int(v) for v in line[0]]
                dx = x2 - x1
                dy = y2 - y1
                if abs(dx) < 2:
                    continue
                slope = dy / float(dx)
                if not (0.40 <= abs(slope) <= 2.40):
                    continue
                length = float(np.hypot(dx, dy))
                mx = 0.5 * (x1 + x2)
                if slope < -0.42 and mx < 0.62 * ww:
                    left_segs.append((x1, y1, x2, y2, slope, length))
                elif slope > 0.42 and mx > 0.38 * ww:
                    right_segs.append((x1, y1, x2, y2, slope, length))

        y_bottom = int(0.97 * wh)
        y_top = int(0.62 * wh)
        raw_left = self._fit_lane_side(
            "left", left_segs, lane_color_mask, y_bottom, y_top
        )
        raw_right = self._fit_lane_side(
            "right", right_segs, lane_color_mask, y_bottom, y_top
        )

        # Pair geometry sanity check before temporal commit
        if raw_left is not None and raw_right is not None:
            width_bot = raw_right[0] - raw_left[0]
            if not (0.24 * ww <= width_bot <= 0.96 * ww) or raw_left[1] >= raw_right[1]:
                # Keep the higher-confidence side
                if raw_left[3] >= raw_right[3]:
                    raw_right = None
                else:
                    raw_left = None

        left_lane_w = (
            self._apply_temporal_smoothing("left", raw_left, y_bottom, y_top)
            if is_video
            else self._fit_to_obj("left", raw_left, y_bottom, y_top)
        )
        right_lane_w = (
            self._apply_temporal_smoothing("right", raw_right, y_bottom, y_top)
            if is_video
            else self._fit_to_obj("right", raw_right, y_bottom, y_top)
        )

        # Post-smoothing non-crossing corridor check: never emit a bowtie X corridor
        if left_lane_w is not None and right_lane_w is not None:
            bot_gap = right_lane_w.x_bottom - left_lane_w.x_bottom
            top_gap = right_lane_w.x_top - left_lane_w.x_top
            if bot_gap < 0.22 * ww or top_gap < 0.015 * ww:
                if (left_lane_w.confidence >= right_lane_w.confidence) and not left_lane_w.is_interpolated:
                    right_lane_w = None
                    self._smooth_lanes.pop("right", None)
                    self._last_lane_objs["right"] = None
                else:
                    left_lane_w = None
                    self._smooth_lanes.pop("left", None)
                    self._last_lane_objs["left"] = None

        vehicles_w, vehicle_edges_w = self._detect_vehicles(
            enhanced, lighting, left_lane_w, right_lane_w, is_video=is_video
        )

        # Rescale lane & vehicle coordinates back to original frame dimensions
        def _rescale_lane(ln: LaneLine | None) -> LaneLine | None:
            if ln is None:
                return None
            return LaneLine(
                side=ln.side,
                x_bottom=ln.x_bottom * scale,
                y_bottom=int(round(ln.y_bottom * scale)),
                x_top=ln.x_top * scale,
                y_top=int(round(ln.y_top * scale)),
                slope=ln.slope,
                segment_count=ln.segment_count,
                confidence=ln.confidence,
                is_interpolated=ln.is_interpolated,
            )

        left_lane = _rescale_lane(left_lane_w)
        right_lane = _rescale_lane(right_lane_w)
        vehicles = [
            VehicleBox(
                x=int(round(v.x * scale)),
                y=int(round(v.y * scale)),
                w=int(round(v.w * scale)),
                h=int(round(v.h * scale)),
                score=v.score,
                in_ego_lane=v.in_ego_lane,
                proximity=v.proximity,
            )
            for v in vehicles_w
        ]

        both = left_lane is not None and right_lane is not None
        lane_center_px = None
        lane_width_px = None
        offset_px = None
        offset_m = None
        departure = "UNKNOWN"

        if both:
            lane_center_px = 0.5 * (left_lane.x_bottom + right_lane.x_bottom)
            lane_width_px = max(1.0, right_lane.x_bottom - left_lane.x_bottom)
            vehicle_center_px = 0.5 * orig_w
            offset_px = vehicle_center_px - lane_center_px
            offset_m = (offset_px / lane_width_px) * STANDARD_LANE_WIDTH_M
            if offset_m < -self.departure_thresh_m:
                departure = "LEFT_DEPARTURE"
            elif offset_m > self.departure_thresh_m:
                departure = "RIGHT_DEPARTURE"
            else:
                departure = "CENTERED"

        res = FrameResult(
            frame_idx=self._frame_count,
            lighting=lighting,
            mean_luma=mean_luma,
            left_lane=left_lane,
            right_lane=right_lane,
            both_lanes_detected=both,
            lane_center_px=lane_center_px,
            lane_width_px=lane_width_px,
            lateral_offset_px=offset_px,
            lateral_offset_m=offset_m,
            departure_status=departure,
            vehicles=vehicles,
        )
        self._frame_count += 1

        if not return_debug:
            return res, None

        debug = {
            "roi_poly": (roi_poly.astype(np.float32) * scale).astype(np.int32),
            "masked_edges": cv2.resize(
                masked_edges, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            ),
            "left_segs": [
                (
                    int(round(s[0] * scale)),
                    int(round(s[1] * scale)),
                    int(round(s[2] * scale)),
                    int(round(s[3] * scale)),
                )
                for s in left_segs
            ],
            "right_segs": [
                (
                    int(round(s[0] * scale)),
                    int(round(s[1] * scale)),
                    int(round(s[2] * scale)),
                    int(round(s[3] * scale)),
                )
                for s in right_segs
            ],
            "vehicle_edges": cv2.resize(
                vehicle_edges_w, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            ),
        }
        return res, debug

    @staticmethod
    def _fit_to_obj(
        side: str,
        raw_fit: tuple[float, float, int, float] | None,
        y_bottom: int,
        y_top: int,
    ) -> LaneLine | None:
        if raw_fit is None:
            return None
        x_bot, x_top, seg_cnt, conf = raw_fit
        dx = x_top - x_bot
        slope = (y_top - y_bottom) / dx if abs(dx) > 1e-3 else 999.0
        return LaneLine(
            side=side,
            x_bottom=x_bot,
            y_bottom=y_bottom,
            x_top=x_top,
            y_top=y_top,
            slope=slope,
            segment_count=seg_cnt,
            confidence=conf,
            is_interpolated=False,
        )


def render_annotated_frame(bgr: np.ndarray, res: FrameResult) -> np.ndarray:
    """Draw lane corridor, fitted lines, departure gauge, vehicle boxes, and telemetry HUD."""
    out = bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.65, h / 540.0)

    is_departing = res.departure_status in ("LEFT_DEPARTURE", "RIGHT_DEPARTURE")
    corridor_color = (40, 90, 240) if is_departing else (40, 195, 95)

    # 1. Translucent lane corridor polygon
    if res.left_lane is not None and res.right_lane is not None:
        poly = np.array(
            [
                [
                    (int(res.left_lane.x_bottom), res.left_lane.y_bottom),
                    (int(res.left_lane.x_top), res.left_lane.y_top),
                    (int(res.right_lane.x_top), res.right_lane.y_top),
                    (int(res.right_lane.x_bottom), res.right_lane.y_bottom),
                ]
            ],
            dtype=np.int32,
        )
        overlay = out.copy()
        cv2.fillPoly(overlay, poly, corridor_color)
        cv2.addWeighted(overlay, 0.24, out, 0.76, 0, out)

        # Lane centerline & vehicle heading ticks near bottom
        cx_bot = int(round(res.lane_center_px))
        cx_top = int(round(0.5 * (res.left_lane.x_top + res.right_lane.x_top)))
        cv2.line(
            out,
            (cx_bot, res.left_lane.y_bottom),
            (cx_top, res.left_lane.y_top),
            (220, 240, 240),
            max(1, int(round(1.5 * scale))),
            cv2.LINE_AA,
        )
        # Vehicle center reference tick at bottom
        vx = w // 2
        y_tick = int(0.95 * h)
        cv2.line(
            out,
            (vx, y_tick - int(12 * scale)),
            (vx, y_tick + int(6 * scale)),
            (255, 220, 60),
            max(2, int(round(2.5 * scale))),
        )
        cv2.circle(out, (cx_bot, y_tick), max(4, int(round(5 * scale))), (0, 255, 200), -1)

    # 2. Individual fitted lane boundaries
    for ln in (res.left_lane, res.right_lane):
        if ln is None:
            continue
        if ln.is_interpolated:
            color = (0, 195, 255)  # amber dashed-hold
        elif ln.side == "left":
            color = (60, 235, 110)
        else:
            color = (255, 175, 45)
        cv2.line(
            out,
            (int(round(ln.x_bottom)), ln.y_bottom),
            (int(round(ln.x_top)), ln.y_top),
            color,
            max(3, int(round(5 * scale))),
            cv2.LINE_AA,
        )

    # 3. Vehicle-edge bounding boxes
    for v in res.vehicles:
        box_color = (40, 75, 255) if (v.in_ego_lane and v.proximity == "CLOSE") else (
            (0, 210, 255) if v.in_ego_lane else (235, 185, 65)
        )
        thick = max(2, int(round(2.5 * scale)))
        cv2.rectangle(out, (v.x, v.y), (v.x + v.w, v.y + v.h), box_color, thick)
        tag = f"{'EGO-VEH' if v.in_ego_lane else 'ADJ-VEH'} [{v.proximity}]"
        ty = max(int(22 * scale), v.y - int(6 * scale))
        (tw, th), _ = cv2.getTextSize(
            tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, 1
        )
        cv2.rectangle(
            out,
            (v.x, ty - th - int(4 * scale)),
            (v.x + tw + int(6 * scale), ty + int(3 * scale)),
            (20, 22, 26),
            -1,
        )
        cv2.putText(
            out,
            tag,
            (v.x + int(3 * scale), ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45 * scale,
            box_color,
            1,
            cv2.LINE_AA,
        )

    # 4. Crisp top HUD strip (ASCII only)
    hud_h = int(round(60 * scale))
    hud = out[:hud_h, :].copy()
    cv2.rectangle(hud, (0, 0), (w, hud_h), (18, 20, 24), -1)
    cv2.addWeighted(hud, 0.78, out[:hud_h, :], 0.22, 0, out[:hud_h, :])

    offset_str = (
        f"{res.lateral_offset_m:+.2f}m" if res.lateral_offset_m is not None else "N/A"
    )
    line1 = (
        f"Mode: {res.lighting.upper()} (L={res.mean_luma:.0f}) | "
        f"Frame: {res.frame_idx:04d} | "
        f"Offset: {offset_str} | "
        f"Vehicles: {len(res.vehicles)}"
    )
    cv2.putText(
        out,
        line1,
        (int(14 * scale), int(23 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54 * scale,
        (235, 240, 245),
        max(1, int(round(scale))),
        cv2.LINE_AA,
    )

    if res.departure_status == "LEFT_DEPARTURE":
        warn_txt = "WARNING: LANE DEPARTURE LEFT"
        warn_col = (60, 95, 255)
    elif res.departure_status == "RIGHT_DEPARTURE":
        warn_txt = "WARNING: LANE DEPARTURE RIGHT"
        warn_col = (60, 95, 255)
    elif res.departure_status == "CENTERED":
        warn_txt = "STATUS: CENTERED IN LANE"
        warn_col = (85, 235, 130)
    else:
        warn_txt = "STATUS: SINGLE / PARTIAL LANE"
        warn_col = (0, 205, 255)

    cv2.putText(
        out,
        warn_txt,
        (int(14 * scale), int(48 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55 * scale,
        warn_col,
        max(1, int(round(1.4 * scale))),
        cv2.LINE_AA,
    )

    return out


def render_pipeline_grid(
    bgr: np.ndarray, res: FrameResult, debug: dict[str, Any]
) -> np.ndarray:
    """Create a 2x2 diagnostic grid showing each auditable pipeline stage."""
    h, w = bgr.shape[:2]
    pw, ph = 560, int(round(560 * h / float(w)))

    # Panel 1: Input + Trapezoidal ROI
    p1 = bgr.copy()
    cv2.polylines(p1, debug["roi_poly"], isClosed=True, color=(0, 225, 255), thickness=2)
    p1 = cv2.resize(p1, (pw, ph), interpolation=cv2.INTER_AREA)
    p1 = np.vstack([_header_bar(pw, "1. Input Frame + Trapezoidal ROI"), p1])

    # Panel 2: Masked Canny Edges
    edges_bgr = cv2.cvtColor(debug["masked_edges"], cv2.COLOR_GRAY2BGR)
    p2 = cv2.resize(edges_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    p2 = np.vstack([_header_bar(pw, "2. Color-Boosted Canny Edges in ROI"), p2])

    # Panel 3: Hough Left/Right Segments + Vehicle Edges
    p3 = (bgr * 0.35).astype(np.uint8)
    veh_tint = np.zeros_like(bgr)
    veh_tint[:, :, 1] = debug["vehicle_edges"]
    veh_tint[:, :, 2] = debug["vehicle_edges"]
    p3 = cv2.addWeighted(p3, 1.0, veh_tint, 0.75, 0)
    for x1, y1, x2, y2 in debug["left_segs"]:
        cv2.line(p3, (x1, y1), (x2, y2), (70, 240, 110), 2)
    for x1, y1, x2, y2 in debug["right_segs"]:
        cv2.line(p3, (x1, y1), (x2, y2), (255, 180, 55), 2)
    p3 = cv2.resize(p3, (pw, ph), interpolation=cv2.INTER_AREA)
    p3 = np.vstack([_header_bar(pw, "3. Hough Lane Segments + Vehicle Edges"), p3])

    # Panel 4: Final Annotated Frame
    p4 = render_annotated_frame(bgr, res)
    p4 = cv2.resize(p4, (pw, ph), interpolation=cv2.INTER_AREA)
    p4 = np.vstack([_header_bar(pw, "4. Smoothed Lanes, Vehicles & Departure HUD"), p4])

    top = np.hstack([p1, p2])
    bot = np.hstack([p3, p4])
    return np.vstack([top, bot])


def render_robustness_report(summaries: list[ClipSummary]) -> np.ndarray:
    """Render a clean Day vs. Night robustness table & comparison bar chart."""
    w = 1080
    row_h = 34
    table_h = 110 + max(1, len(summaries)) * row_h
    chart_h = 270
    h = table_h + chart_h + 60
    canvas = np.full((h, w, 3), (24, 26, 32), dtype=np.uint8)

    cv2.putText(
        canvas,
        "Day vs. Night Ring-Road Robustness Report (Classical Pipeline)",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.74,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.line(canvas, (24, 48), (w - 24, 48), (65, 70, 82), 1)

    headers = [
        ("Clip Name", 24),
        ("Mode", 295),
        ("Frames", 375),
        ("Both-Lanes%", 465),
        ("Jitter(px)", 600),
        ("Depart%", 720),
        ("Veh-Det%", 835),
        ("Avg-Luma", 955),
    ]
    for title, x in headers:
        cv2.putText(
            canvas,
            title,
            (x, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (175, 190, 210),
            1,
            cv2.LINE_AA,
        )

    for idx, s in enumerate(summaries):
        y = 106 + idx * row_h
        if idx % 2 == 0:
            cv2.rectangle(canvas, (20, y - 22), (w - 20, y + 8), (32, 35, 42), -1)
        mode_col = (80, 215, 255) if s.lighting_majority == "day" else (240, 155, 85)
        name_short = s.name[:28] + (".." if len(s.name) > 28 else "")
        vals = [
            (name_short, 24, (235, 238, 242)),
            (s.lighting_majority.upper(), 295, mode_col),
            (str(s.total_frames), 385, (220, 224, 230)),
            (f"{s.both_lanes_rate_pct:.1f}%", 475, (90, 230, 130)),
            (f"{s.lane_jitter_px:.1f}", 615, (220, 224, 230)),
            (f"{s.departure_rate_pct:.1f}%", 730, (255, 195, 80)),
            (f"{s.vehicle_frame_rate_pct:.1f}%", 845, (140, 210, 255)),
            (f"{s.mean_luma:.1f}", 965, (200, 205, 212)),
        ]
        for txt, x, col in vals:
            cv2.putText(
                canvas,
                txt,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                col,
                1,
                cv2.LINE_AA,
            )

    # Bar chart section: Both-Lanes Rate % and Vehicle Detection % per clip
    cy0 = table_h + 24
    cv2.line(canvas, (24, cy0 - 12), (w - 24, cy0 - 12), (65, 70, 82), 1)
    cv2.putText(
        canvas,
        "Per-Clip Both-Lanes Rate (%) [Green] vs. Vehicle-Edge Detection (%) [Blue]",
        (24, cy0 + 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 220, 232),
        1,
        cv2.LINE_AA,
    )

    chart_top = cy0 + 54
    chart_bot = h - 55
    usable_h = max(60, chart_bot - chart_top)
    cv2.line(canvas, (70, chart_bot), (w - 30, chart_bot), (110, 118, 130), 1)
    for pct in (0, 25, 50, 75, 100):
        yy = chart_bot - int((pct / 100.0) * usable_h)
        cv2.line(canvas, (70, yy), (w - 30, yy), (45, 48, 56), 1)
        cv2.putText(
            canvas,
            f"{pct}%",
            (24, yy + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (150, 158, 170),
            1,
        )

    n = max(1, len(summaries))
    slot_w = (w - 110) // n
    bar_w = max(14, min(36, slot_w // 3))
    for i, s in enumerate(summaries):
        gx = 90 + i * slot_w
        h_lane = int((s.both_lanes_rate_pct / 100.0) * usable_h)
        h_veh = int((s.vehicle_frame_rate_pct / 100.0) * usable_h)
        cv2.rectangle(
            canvas,
            (gx, chart_bot - h_lane),
            (gx + bar_w, chart_bot),
            (75, 220, 120),
            -1,
        )
        cv2.rectangle(
            canvas,
            (gx + bar_w + 6, chart_bot - h_veh),
            (gx + 2 * bar_w + 6, chart_bot),
            (245, 175, 65),
            -1,
        )
        cv2.putText(
            canvas,
            f"{s.both_lanes_rate_pct:.0f}",
            (gx, max(chart_top - 12, chart_bot - h_lane - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (140, 240, 170),
            1,
        )
        cv2.putText(
            canvas,
            f"{s.vehicle_frame_rate_pct:.0f}",
            (gx + bar_w + 6, max(chart_top - 12, chart_bot - h_veh - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (250, 200, 110),
            1,
        )
        lbl = f"{s.name[:14]} ({s.lighting_majority[0].upper()})"
        cv2.putText(
            canvas,
            lbl,
            (gx - 6, chart_bot + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (200, 206, 214),
            1,
            cv2.LINE_AA,
        )

    return canvas
