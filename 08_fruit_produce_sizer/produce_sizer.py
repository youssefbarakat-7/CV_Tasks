"""
Photogrammetric Fruit & Produce Sizer & Ripeness Grader (Project #08)
=====================================================================

Tier 2 pipeline:
  1. One-time camera calibration via OpenCV chessboard corner detection +
     cv2.calibrateCamera (K, dist, reprojection RMSE) and image undistortion.
  2. Planar scale calibration & optional perspective rectification:
       - "checkerboard": detects an in-plane calibration card (e.g. 4x3) and
         warps the tilted view via homography onto an orthographic metric plane.
       - "ruler": locates a horizontal/vertical metric ruler strip and measures
         its 1 mm / 10 mm tick period via FFT + autocorrelation peak analysis.
       - "manual": caller-supplied px/mm.
  3. Background-invariant produce segmentation via weighted CIELAB distance +
     Otsu thresholding + GrabCut refinement + controlled distance-transform
     watershed for touching produce (without over-splitting lobed fruit).
  4. Real-world metric sizing (length_mm, width_mm, equivalent diameter, area,
     spheroid volume) and CIELAB/HSV ripeness & export-grade classification for
     tomatoes and dates.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.segmentation import watershed


@dataclass
class CameraCalibration:
    """Camera intrinsic matrix and lens distortion model."""

    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]  # (width, height)
    reprojection_error_px: float
    board_size: tuple[int, int]
    square_mm: float

    def save(self, path: Path) -> None:
        payload = {
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "reprojection_error_px": round(float(self.reprojection_error_px), 4),
            "board_size": [int(self.board_size[0]), int(self.board_size[1])],
            "square_mm": float(self.square_mm),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CameraCalibration":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            K=np.asarray(data["K"], dtype=np.float64),
            dist=np.asarray(data["dist"], dtype=np.float64),
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            reprojection_error_px=float(data["reprojection_error_px"]),
            board_size=(int(data["board_size"][0]), int(data["board_size"][1])),
            square_mm=float(data["square_mm"]),
        )

    def undistort(self, bgr: np.ndarray) -> np.ndarray:
        """Rectify radial/tangential lens distortion while preserving full FOV."""
        h, w = bgr.shape[:2]
        # Scale K proportionally if caller image resolution differs from calibration size
        cw, ch = self.image_size
        if cw > 0 and ch > 0 and (w != cw or h != ch):
            sx, sy = w / float(cw), h / float(ch)
            K_scaled = self.K.copy()
            K_scaled[0, :] *= sx
            K_scaled[1, :] *= sy
        else:
            K_scaled = self.K
        new_K, _ = cv2.getOptimalNewCameraMatrix(K_scaled, self.dist, (w, h), 0.0, (w, h))
        return cv2.undistort(bgr, K_scaled, self.dist, None, new_K)


def calibrate_camera_from_folder(
    folder: Path,
    board_size: tuple[int, int] = (9, 6),
    square_mm: float = 25.0,
) -> CameraCalibration:
    """Calibrate intrinsics (K, dist) from a folder of checkerboard images."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not images:
        raise RuntimeError(f"No calibration images found in {folder}")

    cols, rows = board_size
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(
            gray,
            board_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if found:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(refined)

    if len(obj_points) < 3 or img_size is None:
        raise RuntimeError(
            f"Found {len(obj_points)} valid {cols}x{rows} checkerboards in {folder}; need >= 3."
        )

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )
    # Compute mean Euclidean reprojection error across all corners
    tot_err = 0.0
    tot_pts = 0
    for obj, img_p, rv, tv in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        err = cv2.norm(img_p, proj, cv2.NORM_L2)
        tot_err += err * err
        tot_pts += len(obj)
    rmse = math.sqrt(tot_err / max(1, tot_pts))

    return CameraCalibration(
        K=K,
        dist=dist,
        image_size=img_size,
        reprojection_error_px=rmse if rms is not None else 0.0,
        board_size=board_size,
        square_mm=square_mm,
    )


@dataclass
class ReferenceDetection:
    """Calibrated planar scale and optional homography metadata."""

    method: str  # "checkerboard", "ruler", "manual"
    px_per_mm: float
    rectified: bool
    mask_bbox: tuple[int, int, int, int] | None  # (x, y, w, h) in rectified image
    corners_px: list[list[float]] = field(default_factory=list)
    confidence: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "px_per_mm": round(float(self.px_per_mm), 4),
            "rectified": bool(self.rectified),
            "mask_bbox": list(self.mask_bbox) if self.mask_bbox else None,
            "confidence": round(float(self.confidence), 3),
            "notes": self.notes,
        }


@dataclass
class ProduceItem:
    """Measured metric size and color/ripeness grade for a single produce piece."""

    item_id: int
    produce_type: str  # "tomato" or "date"
    bbox: tuple[int, int, int, int]
    center_px: tuple[float, float]
    length_mm: float
    width_mm: float
    equiv_diameter_mm: float
    area_cm2: float
    est_volume_cm3: float
    aspect_ratio: float
    circularity: float
    mean_lab: tuple[float, float, float]
    mean_hsv: tuple[float, float, float]
    blemish_pct: float
    ripeness: str
    size_class: str
    quality_grade: str
    contour: np.ndarray = field(repr=False)
    min_rect: Any = field(repr=False, default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": int(self.item_id),
            "produce_type": self.produce_type,
            "bbox": [int(v) for v in self.bbox],
            "center_px": [round(float(self.center_px[0]), 1), round(float(self.center_px[1]), 1)],
            "length_mm": round(float(self.length_mm), 2),
            "width_mm": round(float(self.width_mm), 2),
            "equiv_diameter_mm": round(float(self.equiv_diameter_mm), 2),
            "area_cm2": round(float(self.area_cm2), 2),
            "est_volume_cm3": round(float(self.est_volume_cm3), 2),
            "aspect_ratio": round(float(self.aspect_ratio), 3),
            "circularity": round(float(self.circularity), 3),
            "mean_lab": [round(float(v), 1) for v in self.mean_lab],
            "mean_hsv": [round(float(v), 1) for v in self.mean_hsv],
            "blemish_pct": round(float(self.blemish_pct), 2),
            "ripeness": self.ripeness,
            "size_class": self.size_class,
            "quality_grade": self.quality_grade,
        }


@dataclass
class ImageMeasurementResult:
    """Complete measurement and grading output for one image."""

    filename: str
    width: int
    height: int
    produce_type: str
    reference: ReferenceDetection
    items: list[ProduceItem]
    counts_by_ripeness: dict[str, int]
    counts_by_grade: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "width": int(self.width),
            "height": int(self.height),
            "produce_type": self.produce_type,
            "item_count": len(self.items),
            "reference": self.reference.to_dict(),
            "counts_by_ripeness": self.counts_by_ripeness,
            "counts_by_grade": self.counts_by_grade,
            "items": [it.to_dict() for it in self.items],
        }


def _header_bar(width: int, title: str) -> np.ndarray:
    """Create a 34px stacked dark header bar so labels never overlap image content."""
    bar = np.full((34, width, 3), (26, 28, 34), dtype=np.uint8)
    cv2.putText(
        bar,
        title,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return bar


class ProduceSizer:
    """Photogrammetric fruit/produce size & ripeness estimator."""

    def __init__(
        self,
        calibration: CameraCalibration | None = None,
        ref_mode: str = "auto",
        card_board: tuple[int, int] = (4, 3),
        card_square_mm: float = 10.0,
        manual_px_per_mm: float | None = None,
        seg_method: str = "grabcut",
        produce_type: str = "auto",
    ) -> None:
        self.calibration = calibration
        self.ref_mode = ref_mode
        self.card_board = card_board
        self.card_square_mm = float(card_square_mm)
        self.manual_px_per_mm = manual_px_per_mm
        self.seg_method = seg_method
        self.produce_type = produce_type

    def _try_checkerboard_rectify(
        self, bgr: np.ndarray, target_ppm: float = 5.0
    ) -> tuple[np.ndarray, ReferenceDetection] | None:
        """
        Detect an in-plane checkerboard calibration card, compute planar homography H
        to a metric top-down canvas, and warp the entire frame into true millimeters.
        """
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = bgr.shape[:2]
        cols, rows = self.card_board
        found, corners = cv2.findChessboardCorners(
            gray,
            self.card_board,
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if not found:
            return None

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criteria)
        pts = corners.reshape(-1, 2)

        # Real-world card grid coordinates in mm
        grid_mm = np.zeros((rows * cols, 2), dtype=np.float32)
        grid_mm[:, :] = (
            np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * self.card_square_mm
        )

        # Estimate natural local pixel scale first so target_ppm preserves crisp detail
        dx = np.linalg.norm(pts[1] - pts[0])
        est_ppm = float(dx / max(1e-3, self.card_square_mm))
        eff_ppm = float(np.clip(est_ppm, 3.5, 8.0)) if target_ppm <= 0 else target_ppm
        eff_ppm = max(3.5, min(7.5, est_ppm))

        # Initial homography maps detected points -> metric coordinates scaled by eff_ppm
        dst_metric_px = grid_mm * eff_ppm
        H0, _ = cv2.findHomography(pts, dst_metric_px, method=0)
        if H0 is None:
            return None

        # Shift H0 so the whole original frame bounding box lands inside positive canvas coords
        frame_corners = np.array(
            [[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]], dtype=np.float32
        )
        warped_bounds = cv2.perspectiveTransform(frame_corners, H0)[0]
        min_xy = np.min(warped_bounds, axis=0)
        max_xy = np.max(warped_bounds, axis=0)
        out_w = int(math.ceil(max_xy[0] - min_xy[0]))
        out_h = int(math.ceil(max_xy[1] - min_xy[1]))

        # Guard against pathological extreme perspective blow-ups
        if out_w > 2600 or out_h > 2200 or out_w < 100 or out_h < 100:
            shrink = min(2200.0 / max(out_w, 1), 1800.0 / max(out_h, 1), 1.0)
            eff_ppm *= shrink
            H0 = np.diag([shrink, shrink, 1.0]) @ H0
            warped_bounds = cv2.perspectiveTransform(frame_corners, H0)[0]
            min_xy = np.min(warped_bounds, axis=0)
            max_xy = np.max(warped_bounds, axis=0)
            out_w = int(math.ceil(max_xy[0] - min_xy[0]))
            out_h = int(math.ceil(max_xy[1] - min_xy[1]))

        T = np.array(
            [[1.0, 0.0, -min_xy[0]], [0.0, 1.0, -min_xy[1]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        H = T @ H0
        rectified = cv2.warpPerspective(
            bgr,
            H,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        warped_card_pts = cv2.perspectiveTransform(pts.reshape(1, -1, 2), H)[0]
        # Card white border extends ~0.65 square beyond outer corners
        pad = int(round(0.95 * self.card_square_mm * eff_ppm))
        cx1 = max(0, int(np.min(warped_card_pts[:, 0])) - pad)
        cy1 = max(0, int(np.min(warped_card_pts[:, 1])) - pad)
        cx2 = min(out_w, int(np.max(warped_card_pts[:, 0])) + pad)
        cy2 = min(out_h, int(np.max(warped_card_pts[:, 1])) + pad)

        ref = ReferenceDetection(
            method="checkerboard",
            px_per_mm=eff_ppm,
            rectified=True,
            mask_bbox=(cx1, cy1, cx2 - cx1, cy2 - cy1),
            corners_px=[[float(p[0]), float(p[1])] for p in warped_card_pts],
            confidence=0.98,
            notes=f"{cols}x{rows} card ({self.card_square_mm:.1f}mm/sq), rectified plane",
        )
        return rectified, ref

    def _try_ruler_scale(self, bgr: np.ndarray) -> ReferenceDetection | None:
        """
        Detect a metric ruler strip (horizontal bottom/top band) and measure 1 mm & 10 mm
        tick mark spacing using high-pass vertical tick projection + spectral/autocorrelation
        harmonic matching.
        """
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Search bottom and top 22% strips for the strongest 1 mm tick-comb row
        candidate_bands = [
            ("bottom", int(0.82 * h), h),
            ("top", 0, int(0.18 * h)),
        ]

        best_score = -1.0
        best_result: ReferenceDetection | None = None

        for side_name, y0, y1 in candidate_bands:
            strip = gray[y0:y1, :]
            sh, sw = strip.shape[:2]
            if sh < 24 or sw < 200:
                continue

            # Sliding narrow horizontal black-hat isolates crisp dark vertical tick strokes
            blackhat = cv2.morphologyEx(
                strip,
                cv2.MORPH_BLACKHAT,
                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)),
            )

            best_row_score = -1.0
            best_lag = None
            best_ry = 0
            band_h = max(6, min(14, sh // 6))
            for ry in range(0, sh - band_h + 1, 2):
                prof = np.mean(blackhat[ry : ry + band_h, :], axis=0).astype(np.float64)
                prof[: int(0.03 * sw)] = 0.0
                prof[int(0.97 * sw) :] = 0.0
                energy = float(np.std(prof))
                if energy < 4.5:
                    continue
                prof -= np.mean(prof)

                n_fft = 1 << int(math.ceil(math.log2(2 * sw)))
                spec = np.abs(np.fft.rfft(prof, n=n_fft)) ** 2
                ac = np.fft.irfft(spec, n=n_fft)[: sw // 2].real
                if ac[0] <= 1e-6:
                    continue
                ac /= ac[0]

                # A metric ruler across a tabletop photo spans ~8 cm to ~35 cm
                min_lag = max(3, int(round(sw / 360.0)))
                max_lag = min(sw // 30, int(round(sw / 75.0)))
                if max_lag <= min_lag + 2:
                    continue

                window = ac[min_lag:max_lag]
                rel_peak = int(np.argmax(window))
                lag_1mm = float(min_lag + rel_peak)
                peak_val = float(window[rel_peak])
                if peak_val < 0.22:
                    continue

                # Parabolic sub-pixel interpolation around peak
                idx = min_lag + rel_peak
                if 1 <= idx < len(ac) - 1:
                    denom = 2.0 * (ac[idx - 1] - 2.0 * ac[idx] + ac[idx + 1])
                    if abs(denom) > 1e-8:
                        delta = np.clip((ac[idx - 1] - ac[idx + 1]) / denom, -0.5, 0.5)
                        lag_1mm += float(delta)

                # Guard against octave doubling (2 mm harmonic aligning with 10/20 mm ticks)
                half_idx = int(round(0.5 * lag_1mm))
                if half_idx >= min_lag:
                    half_peak = float(np.max(ac[max(min_lag, half_idx - 1) : half_idx + 2]))
                    if half_peak >= 0.42 * peak_val:
                        h_loc = int(
                            max(min_lag, half_idx - 1)
                            + np.argmax(ac[max(min_lag, half_idx - 1) : half_idx + 2])
                        )
                        lag_1mm = float(h_loc)
                        if 1 <= h_loc < len(ac) - 1:
                            denom_h = 2.0 * (ac[h_loc - 1] - 2.0 * ac[h_loc] + ac[h_loc + 1])
                            if abs(denom_h) > 1e-8:
                                lag_1mm += float(
                                    np.clip((ac[h_loc - 1] - ac[h_loc + 1]) / denom_h, -0.5, 0.5)
                                )
                        peak_val = half_peak

                # Harmonic check at 5 mm and 10 mm major tick intervals (prefer fundamental 1 mm)
                h5 = int(round(5.0 * lag_1mm))
                h10 = int(round(10.0 * lag_1mm))
                harm = 0.0
                if h5 < len(ac):
                    harm += max(0.0, float(np.max(ac[max(0, h5 - 2) : h5 + 3])))
                if h10 < len(ac):
                    harm += max(0.0, float(np.max(ac[max(0, h10 - 3) : h10 + 4])))

                comb_score = peak_val * (1.0 + 0.7 * harm) * math.sqrt(min(energy, 40.0))
                if comb_score > best_row_score:
                    best_row_score = comb_score
                    best_lag = lag_1mm
                    best_ry = y0 + ry

            if best_lag is not None and best_row_score > best_score:
                best_score = best_row_score
                ruler_top = max(0, best_ry - int(0.015 * h)) if side_name == "bottom" else 0
                ruler_bot = h if side_name == "bottom" else min(h, best_ry + int(0.11 * h))
                best_result = ReferenceDetection(
                    method="ruler",
                    px_per_mm=float(best_lag),
                    rectified=False,
                    mask_bbox=(0, ruler_top, w, ruler_bot - ruler_top),
                    confidence=min(0.99, float(best_row_score / 7.5)),
                    notes=f"Metric ruler ({side_name} strip, 1mm tick period={best_lag:.2f}px)",
                )

        return best_result

    def detect_reference_and_rectify(
        self, bgr: np.ndarray
    ) -> tuple[np.ndarray, ReferenceDetection]:
        """Undistort image (if calibration supplied), calibrate scale, and rectify plane."""
        work = self.calibration.undistort(bgr) if self.calibration is not None else bgr.copy()

        if self.ref_mode in ("auto", "checkerboard"):
            res = self._try_checkerboard_rectify(work)
            if res is not None:
                return res
            if self.ref_mode == "checkerboard":
                raise RuntimeError("Checkerboard reference requested but not detected.")

        if self.ref_mode in ("auto", "ruler"):
            ref = self._try_ruler_scale(work)
            if ref is not None:
                return work, ref
            if self.ref_mode == "ruler":
                raise RuntimeError("Metric ruler reference requested but not detected.")

        if self.manual_px_per_mm is not None and self.manual_px_per_mm > 0:
            return work, ReferenceDetection(
                method="manual",
                px_per_mm=float(self.manual_px_per_mm),
                rectified=False,
                mask_bbox=None,
                confidence=1.0,
                notes=f"Manual scale ({self.manual_px_per_mm:.3f} px/mm)",
            )

        raise RuntimeError(
            "Could not auto-detect checkerboard card or metric ruler; supply --px-per-mm."
        )

    def segment_produce(
        self, bgr: np.ndarray, ref: ReferenceDetection
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        """
        Segment individual produce pieces using chromatic-weighted CIELAB background
        distance -> Otsu threshold -> optional GrabCut refinement -> controlled watershed.
        Returns (contours, otsu_prior_mask, final_seg_mask).
        """
        h, w = bgr.shape[:2]
        px_per_mm = ref.px_per_mm
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # Sample neutral background Lab from image border & non-produce neutral pixels
        border_mask = np.zeros((h, w), dtype=bool)
        m = max(6, int(0.03 * min(h, w)))
        border_mask[:m, :] = True
        border_mask[-m:, :] = True
        border_mask[:, :m] = True
        border_mask[:, -m:] = True
        if ref.mask_bbox is not None:
            rx, ry, rw, rh = ref.mask_bbox
            border_mask[max(0, ry) : min(h, ry + rh), max(0, rx) : min(w, rx + rw)] = False

        bg_samples = lab[border_mask] if np.any(border_mask) else lab.reshape(-1, 3)
        bg_med = np.median(bg_samples, axis=0)

        # Weighted Lab distance emphasizes hue/chroma contrast (a*, b*) over soft shadows (L*)
        da = lab[:, :, 1] - bg_med[1]
        db = lab[:, :, 2] - bg_med[2]
        dl = lab[:, :, 0] - bg_med[0]
        lab_dist = np.sqrt(da * da + db * db + 0.22 * dl * dl)

        # Suppress specular white plate highlights & shadows where chroma is very low
        chroma = np.sqrt(da * da + db * db)
        score_u8 = np.clip(lab_dist * 3.2, 0, 255).astype(np.uint8)
        score_u8 = cv2.GaussianBlur(score_u8, (5, 5), 0)

        _, otsu_mask = cv2.threshold(
            score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        # Ensure high-chroma items clearly stand out even on textured tables
        chroma_floor = (chroma > 13.5).astype(np.uint8) * 255
        otsu_mask = cv2.bitwise_and(otsu_mask, chroma_floor)

        # Suppress green tomato stem vines when red/orange/yellow fruit dominate image
        # (prevents stems from gluing cluster tomatoes into a single giant blob!)
        a_ch = lab[:, :, 1]
        b_ch = lab[:, :, 2]
        red_orange_area = np.sum((a_ch > 142) & (b_ch > 135))
        total_fg_area = max(1, int(np.sum(otsu_mask > 0)))
        if red_orange_area > 0.35 * total_fg_area:
            # Dominant red/orange produce scene: keep green stems detached only if thin;
            # green unripe whole tomatoes are thick so morphological open keeps them!
            hue = hsv[:, :, 0]
            green_thin = ((hue >= 32) & (hue <= 85) & (otsu_mask > 0)).astype(np.uint8) * 255
            k_stem = max(3, int(round(3.8 * px_per_mm)) | 1)
            green_thick = cv2.morphologyEx(
                green_thin,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_stem, k_stem)),
            )
            green_stems_only = cv2.subtract(green_thin, green_thick)
            otsu_mask = cv2.subtract(otsu_mask, green_stems_only)

        # Mask out the calibration card / ruler region cleanly
        if ref.mask_bbox is not None:
            rx, ry, rw, rh = ref.mask_bbox
            otsu_mask[max(0, ry) : min(h, ry + rh), max(0, rx) : min(w, rx + rw)] = 0

        # Morphological cleanup & hole fill
        k_open = max(3, int(round(2.0 * px_per_mm)) | 1)
        k_open = min(k_open, 13)
        k_close = max(5, int(round(3.0 * px_per_mm)) | 1)
        k_close = min(k_close, 15)
        otsu_clean = cv2.morphologyEx(
            otsu_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)),
        )
        otsu_clean = cv2.morphologyEx(
            otsu_clean,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
        )

        # Fill interior specular-glare holes
        contours_fill, _ = cv2.findContours(
            otsu_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        filled = np.zeros_like(otsu_clean)
        min_area_px = max(80.0, 110.0 * (px_per_mm ** 2))
        for cnt in contours_fill:
            if cv2.contourArea(cnt) >= min_area_px * 0.45:
                cv2.drawContours(filled, [cnt], -1, 255, thickness=-1)
        otsu_clean = filled

        # GrabCut refinement per bounding ROI (avoids global background/highlight confusion)
        if self.seg_method == "grabcut" and np.any(otsu_clean > 0):
            seg_mask = np.zeros((h, w), dtype=np.uint8)
            k_er = max(3, int(round(1.8 * px_per_mm)) | 1)
            k_di = max(7, int(round(4.5 * px_per_mm)) | 1)
            margin_px = max(12, int(round(6.0 * px_per_mm)))
            roi_cnts, _ = cv2.findContours(
                otsu_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for rcnt in roi_cnts:
                if cv2.contourArea(rcnt) < min_area_px * 0.5:
                    continue
                rx, ry, rw, rh = cv2.boundingRect(rcnt)
                px1 = max(0, rx - margin_px)
                py1 = max(0, ry - margin_px)
                px2 = min(w, rx + rw + margin_px)
                py2 = min(h, ry + rh + margin_px)

                sub_otsu = otsu_clean[py1:py2, px1:px2]
                sub_img = bgr[py1:py2, px1:px2]
                sure_fg = cv2.erode(
                    sub_otsu, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er))
                )
                band = cv2.dilate(
                    sub_otsu, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_di, k_di))
                )
                gc_m = np.full(sub_otsu.shape, cv2.GC_BGD, dtype=np.uint8)
                gc_m[band > 0] = cv2.GC_PR_BGD
                gc_m[sub_otsu > 0] = cv2.GC_PR_FGD
                gc_m[sure_fg > 0] = cv2.GC_FGD

                if np.any(gc_m == cv2.GC_FGD) and np.any(gc_m == cv2.GC_BGD):
                    bg_model = np.zeros((1, 65), dtype=np.float64)
                    fg_model = np.zeros((1, 65), dtype=np.float64)
                    sh_s, sw_s = sub_img.shape[:2]
                    w_scale = min(1.0, 520.0 / max(sh_s, sw_s))
                    if w_scale < 0.99:
                        gw, gh = int(round(sw_s * w_scale)), int(round(sh_s * w_scale))
                        sub_s = cv2.resize(sub_img, (gw, gh), interpolation=cv2.INTER_AREA)
                        gc_s = cv2.resize(gc_m, (gw, gh), interpolation=cv2.INTER_NEAREST)
                        cv2.grabCut(sub_s, gc_s, None, bg_model, fg_model, 3, cv2.GC_INIT_WITH_MASK)
                        out_s = np.where(
                            (gc_s == cv2.GC_FGD) | (gc_s == cv2.GC_PR_FGD), 255, 0
                        ).astype(np.uint8)
                        refined = cv2.resize(out_s, (sw_s, sh_s), interpolation=cv2.INTER_NEAREST)
                    else:
                        cv2.grabCut(sub_img, gc_m, None, bg_model, fg_model, 3, cv2.GC_INIT_WITH_MASK)
                        refined = np.where(
                            (gc_m == cv2.GC_FGD) | (gc_m == cv2.GC_PR_FGD), 255, 0
                        ).astype(np.uint8)

                    # Guard against GrabCut losing dark produce or carving glare holes
                    refined = cv2.bitwise_or(refined, sure_fg)
                    if np.sum(refined > 0) < 0.65 * np.sum(sub_otsu > 0):
                        refined = sub_otsu
                    # Fill any interior specular-highlight holes
                    hole_cnts, _ = cv2.findContours(
                        refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(refined, hole_cnts, -1, 255, thickness=-1)
                else:
                    refined = sub_otsu

                seg_mask[py1:py2, px1:px2] = cv2.bitwise_or(
                    seg_mask[py1:py2, px1:px2], refined
                )
        else:
            seg_mask = otsu_clean.copy()

        # Controlled geometric distance-transform watershed only on concave multi-fruit clusters
        final_contours: list[np.ndarray] = []
        raw_cnts, _ = cv2.findContours(
            seg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in raw_cnts:
            area = cv2.contourArea(cnt)
            if area < min_area_px:
                continue
            hull_area = max(1.0, cv2.contourArea(cv2.convexHull(cnt)))
            solidity = area / hull_area

            # Convex single fruits (including elongated dates) should never be split
            if solidity >= 0.90:
                final_contours.append(cnt)
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            sub_mask = np.zeros((bh + 4, bw + 4), dtype=np.uint8)
            shifted = cnt - np.array([[[x - 2, y - 2]]])
            cv2.drawContours(sub_mask, [shifted], -1, 255, -1)

            dist = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
            sigma = max(1.2, 1.3 * px_per_mm)
            dist_s = cv2.GaussianBlur(dist, (0, 0), sigmaX=sigma)
            max_dist = float(np.max(dist_s))

            # Greedy non-maximum suppression on smoothed distance map (peaks >= 18 mm apart)
            sep_px = max(9, int(round(16.0 * px_per_mm)) | 1)
            local_max = (
                dist_s == cv2.dilate(dist_s, np.ones((sep_px, sep_px), np.uint8))
            ) & (dist_s >= max(5.0, 0.28 * max_dist))
            ys_p, xs_p = np.where(local_max)
            vals_p = dist_s[ys_p, xs_p]
            order = np.argsort(-vals_p)
            seeds: list[tuple[int, int]] = []
            min_sep_sq = (18.0 * px_per_mm) ** 2
            for idx_p in order:
                py_c, px_c = int(ys_p[idx_p]), int(xs_p[idx_p])
                if all((py_c - sy) ** 2 + (px_c - sx) ** 2 >= min_sep_sq for sy, sx in seeds):
                    seeds.append((py_c, px_c))

            if len(seeds) >= 2:
                markers = np.zeros_like(sub_mask, dtype=np.int32)
                for lbl, (sy, sx) in enumerate(seeds, start=1):
                    markers[sy, sx] = lbl
                labels = watershed(-dist_s, markers, mask=(sub_mask > 0), watershed_line=True)
                for lbl in range(1, len(seeds) + 1):
                    piece = np.where(labels == lbl, 255, 0).astype(np.uint8)
                    piece_cnts, _ = cv2.findContours(
                        piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    for pc in piece_cnts:
                        if cv2.contourArea(pc) >= min_area_px:
                            final_contours.append(pc + np.array([[[x - 2, y - 2]]]))
            else:
                final_contours.append(cnt)

        # Clean final segmentation mask from kept contours
        final_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(final_mask, final_contours, -1, 255, thickness=-1)
        # Sort left-to-right, top-to-bottom for deterministic numbering
        final_contours.sort(
            key=lambda c: (cv2.boundingRect(c)[1] // 80, cv2.boundingRect(c)[0])
        )
        return final_contours, otsu_clean, final_mask

    @staticmethod
    def _classify_tomato(
        mean_lab: tuple[float, float, float],
        mean_hsv: tuple[float, float, float],
        blemish_pct: float,
        length_mm: float,
    ) -> tuple[str, str, str]:
        l_val, a_val, b_val = mean_lab
        hue, sat, _ = mean_hsv

        if a_val < 126.0 and 30.0 <= hue <= 85.0:
            ripeness = "Green (Unripe)"
        elif a_val < 141.0:
            ripeness = "Breaker (Turning)"
        elif a_val < 156.0:
            ripeness = "Pink (Semi-Ripe)"
        elif l_val < 92.0 and a_val >= 145.0:
            ripeness = "Overripe"
        else:
            ripeness = "Red (Ripe)"

        if length_mm < 38.0:
            size_cls = "Cherry"
        elif length_mm < 52.0:
            size_cls = "Small"
        elif length_mm < 68.0:
            size_cls = "Medium"
        elif length_mm < 84.0:
            size_cls = "Large"
        else:
            size_cls = "Extra-Large"

        if ripeness == "Green (Unripe)":
            grade = "Hold (Unripe)"
        elif blemish_pct > 14.0 or ripeness == "Overripe":
            grade = "Grade C (Processing)"
        elif blemish_pct <= 5.5 and ripeness in ("Red (Ripe)", "Pink (Semi-Ripe)"):
            grade = "Grade A (Export)"
        else:
            grade = "Grade B (Market)"

        return ripeness, size_cls, grade

    @staticmethod
    def _classify_date(
        mean_lab: tuple[float, float, float],
        mean_hsv: tuple[float, float, float],
        blemish_pct: float,
        length_mm: float,
    ) -> tuple[str, str, str]:
        l_val, a_val, b_val = mean_lab
        if l_val >= 132.0 and b_val >= 158.0:
            ripeness = "Khalal (Yellow)"
        elif l_val >= 82.0:
            ripeness = "Rutab (Amber)"
        else:
            ripeness = "Tamr (Dark)"

        if length_mm < 36.0:
            size_cls = "Small"
        elif length_mm < 44.0:
            size_cls = "Medium"
        elif length_mm < 50.0:
            size_cls = "Large"
        else:
            size_cls = "Jumbo"

        if blemish_pct > 16.0:
            grade = "Grade C (Processing)"
        elif blemish_pct <= 6.0 and size_cls in ("Large", "Jumbo", "Medium"):
            grade = "Grade A (Export)"
        else:
            grade = "Grade B (Market)"

        return ripeness, size_cls, grade

    def measure_image(
        self,
        bgr: np.ndarray,
        filename: str = "image",
        return_debug: bool = False,
    ) -> tuple[ImageMeasurementResult, dict[str, Any] | None]:
        """Full end-to-end measurement & grading for one produce image."""
        rect_bgr, ref = self.detect_reference_and_rectify(bgr)
        h, w = rect_bgr.shape[:2]
        contours, otsu_mask, seg_mask = self.segment_produce(rect_bgr, ref)

        lab = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
        ppm = ref.px_per_mm

        # Precompute geometry & color stats for every contour
        prelim: list[dict[str, Any]] = []
        for cnt in contours:
            area_px = float(cv2.contourArea(cnt))
            perim_px = max(1.0, float(cv2.arcLength(cnt, True)))
            circ = float(4.0 * math.pi * area_px / (perim_px * perim_px))
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), _ = rect
            major_px = max(rw, rh)
            minor_px = min(rw, rh)
            length_mm = major_px / ppm
            width_mm = minor_px / ppm
            area_mm2 = area_px / (ppm * ppm)
            area_cm2 = area_mm2 / 100.0
            equiv_d_mm = 2.0 * math.sqrt(area_mm2 / math.pi)
            vol_cm3 = (math.pi / 6.0) * length_mm * (width_mm ** 2) / 1000.0
            aspect = major_px / max(1.0, minor_px)

            # Erode item mask slightly so background fringe/specular glare are excluded
            item_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(item_mask, [cnt], -1, 255, -1)
            er_k = max(3, int(round(1.8 * ppm)) | 1)
            interior = cv2.erode(
                item_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_k, er_k))
            )
            if np.sum(interior > 0) < 20:
                interior = item_mask

            glare = (hsv[:, :, 2] > 238) & (hsv[:, :, 1] < 48)
            valid = (interior > 0) & (~glare)
            if not np.any(valid):
                valid = interior > 0

            mean_lab = tuple(float(np.mean(lab[:, :, ch][valid])) for ch in range(3))
            mean_hsv = tuple(float(np.mean(hsv[:, :, ch][valid])) for ch in range(3))

            # Blemish metric: dark spots significantly darker than median item lightness
            l_vals = lab[:, :, 0][valid]
            l_med = float(np.median(l_vals))
            blemish_pct = float(100.0 * np.mean(l_vals < (l_med - 42.0)))

            prelim.append(
                {
                    "cnt": cnt,
                    "rect": rect,
                    "bbox": cv2.boundingRect(cnt),
                    "center": (float(cx), float(cy)),
                    "length_mm": float(length_mm),
                    "width_mm": float(width_mm),
                    "equiv_d_mm": float(equiv_d_mm),
                    "area_cm2": float(area_cm2),
                    "vol_cm3": float(vol_cm3),
                    "aspect": float(aspect),
                    "circ": float(circ),
                    "mean_lab": mean_lab,
                    "mean_hsv": mean_hsv,
                    "blemish_pct": blemish_pct,
                }
            )

        # Auto-detect produce type at scene level if requested
        if self.produce_type in ("tomato", "date"):
            scene_type = self.produce_type
        elif prelim:
            med_aspect = float(np.median([p["aspect"] for p in prelim]))
            med_a = float(np.median([p["mean_lab"][1] for p in prelim]))
            scene_type = "date" if (med_aspect >= 1.42 and med_a < 152.0) else "tomato"
        else:
            scene_type = "tomato"

        items: list[ProduceItem] = []
        ripeness_counts: dict[str, int] = {}
        grade_counts: dict[str, int] = {}

        for idx, p in enumerate(prelim, start=1):
            if scene_type == "date":
                rip, sz, grd = self._classify_date(
                    p["mean_lab"], p["mean_hsv"], p["blemish_pct"], p["length_mm"]
                )
            else:
                rip, sz, grd = self._classify_tomato(
                    p["mean_lab"], p["mean_hsv"], p["blemish_pct"], p["length_mm"]
                )

            ripeness_counts[rip] = ripeness_counts.get(rip, 0) + 1
            grade_counts[grd] = grade_counts.get(grd, 0) + 1

            items.append(
                ProduceItem(
                    item_id=idx,
                    produce_type=scene_type,
                    bbox=p["bbox"],
                    center_px=p["center"],
                    length_mm=p["length_mm"],
                    width_mm=p["width_mm"],
                    equiv_diameter_mm=p["equiv_d_mm"],
                    area_cm2=p["area_cm2"],
                    est_volume_cm3=p["vol_cm3"],
                    aspect_ratio=p["aspect"],
                    circularity=p["circ"],
                    mean_lab=p["mean_lab"],
                    mean_hsv=p["mean_hsv"],
                    blemish_pct=p["blemish_pct"],
                    ripeness=rip,
                    size_class=sz,
                    quality_grade=grd,
                    contour=p["cnt"],
                    min_rect=p["rect"],
                )
            )

        result = ImageMeasurementResult(
            filename=filename,
            width=w,
            height=h,
            produce_type=scene_type,
            reference=ref,
            items=items,
            counts_by_ripeness=ripeness_counts,
            counts_by_grade=grade_counts,
        )

        if not return_debug:
            return result, None

        debug = {
            "raw_bgr": bgr,
            "rect_bgr": rect_bgr,
            "otsu_mask": otsu_mask,
            "seg_mask": seg_mask,
        }
        return result, debug


def render_result_image(rect_bgr: np.ndarray, res: ImageMeasurementResult) -> np.ndarray:
    """Render annotated metric overlay with contours, major/minor axes, and grade tags."""
    out = rect_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.75, min(1.35, w / 1000.0))

    # Draw calibrated reference mask highlight gently
    if res.reference.mask_bbox is not None:
        rx, ry, rw, rh = res.reference.mask_bbox
        cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (255, 200, 50), 2)
    for pt in res.reference.corners_px:
        cv2.circle(out, (int(round(pt[0])), int(round(pt[1]))), 3, (0, 235, 255), -1)

    for it in res.items:
        # Color code contour by quality grade
        if it.quality_grade.startswith("Grade A"):
            col = (70, 225, 110)
        elif it.quality_grade.startswith("Grade B"):
            col = (0, 205, 255)
        elif it.quality_grade.startswith("Hold"):
            col = (240, 185, 65)
        else:
            col = (60, 110, 250)

        cv2.drawContours(out, [it.contour], -1, col, max(2, int(round(2.5 * scale))))

        # Draw rotated bounding box + center ID
        if it.min_rect is not None:
            box = cv2.boxPoints(it.min_rect).astype(np.int32)
            cv2.polylines(out, [box], True, (245, 245, 245), 1, cv2.LINE_AA)

        cx, cy = int(round(it.center_px[0])), int(round(it.center_px[1]))
        cv2.circle(out, (cx, cy), max(4, int(round(5 * scale))), (255, 255, 255), -1)

        # Compact multi-line label badge near top-center of item
        lbl1 = f"#{it.item_id}: {it.length_mm:.1f}x{it.width_mm:.1f}mm ({it.size_class})"
        lbl2 = f"{it.ripeness} | {it.quality_grade.split(' ')[0]} {it.quality_grade.split(' ')[1]}"
        font_sz = 0.44 * scale
        (tw1, th1), _ = cv2.getTextSize(lbl1, cv2.FONT_HERSHEY_SIMPLEX, font_sz, 1)
        (tw2, th2), _ = cv2.getTextSize(lbl2, cv2.FONT_HERSHEY_SIMPLEX, font_sz, 1)
        bw = max(tw1, tw2) + int(10 * scale)
        bh = th1 + th2 + int(12 * scale)
        bx = max(6, min(w - bw - 6, cx - bw // 2))
        by = max(44, min(h - bh - 12, it.bbox[1] - bh - 4))
        if it.bbox[1] < 65:
            by = min(h - bh - 8, cy - bh // 2)

        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (18, 20, 25), -1)
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), col, 1)
        cv2.putText(
            out,
            lbl1,
            (bx + int(5 * scale), by + th1 + int(3 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_sz,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            lbl2,
            (bx + int(5 * scale), by + th1 + th2 + int(8 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_sz,
            col,
            1,
            cv2.LINE_AA,
        )

    # Stacked dark top header banner (outside frame content!)
    mean_d = (
        float(np.mean([it.equiv_diameter_mm for it in res.items])) if res.items else 0.0
    )
    banner_txt = (
        f"{res.filename} | Type: {res.produce_type.upper()} | Count: {len(res.items)} | "
        f"Mean D: {mean_d:.1f}mm | Scale: {res.reference.px_per_mm:.2f} px/mm ({res.reference.method})"
    )
    header = _header_bar(w, banner_txt)
    return np.vstack([header, out])


def render_pipeline_grid(
    res: ImageMeasurementResult, debug: dict[str, Any]
) -> np.ndarray:
    """Create a 2x2 diagnostic grid showing calibration, Lab-Otsu, GrabCut, and sizing."""
    raw = debug["raw_bgr"]
    rect = debug["rect_bgr"]
    otsu = debug["otsu_mask"]
    seg = debug["seg_mask"]

    pw = 580
    ph = int(round(pw * rect.shape[0] / float(rect.shape[1])))

    # Panel 1: Raw Input Frame
    p1 = cv2.resize(raw, (pw, ph), interpolation=cv2.INTER_AREA)
    p1 = np.vstack([_header_bar(pw, f"1. Input ({raw.shape[1]}x{raw.shape[0]}) + Ref: {res.reference.method}"), p1])

    # Panel 2: Lab-Otsu Foreground Prior Mask
    p2_vis = cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)
    p2 = cv2.resize(p2_vis, (pw, ph), interpolation=cv2.INTER_AREA)
    p2 = np.vstack([_header_bar(pw, "2. Rectified Plane + Lab-Chroma Otsu Prior"), p2])

    # Panel 3: GrabCut + Controlled Watershed Mask (tinted on scene)
    tint = rect.copy()
    tint[seg == 0] = (tint[seg == 0] * 0.25).astype(np.uint8)
    for it in res.items:
        cv2.drawContours(tint, [it.contour], -1, (0, 230, 120), 2)
    p3 = cv2.resize(tint, (pw, ph), interpolation=cv2.INTER_AREA)
    p3 = np.vstack([_header_bar(pw, "3. GrabCut + Watershed Instance Masks"), p3])

    # Panel 4: Metric Sizing & Ripeness Grade
    ann = render_result_image(rect, res)[34:, :]  # strip top header to reuse 34px panel bar
    p4 = cv2.resize(ann, (pw, ph), interpolation=cv2.INTER_AREA)
    p4 = np.vstack([_header_bar(pw, f"4. Metric Sizing ({res.reference.px_per_mm:.2f} px/mm) & Ripeness Grade"), p4])

    return np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])


def render_grading_summary(results: list[ImageMeasurementResult]) -> np.ndarray:
    """Create a batch inspection report card summarizing produce metrics, ripeness, and grades."""
    w = 1080
    row_h = 34
    table_h = 115 + max(1, len(results)) * row_h
    chart_h = 260
    h = table_h + chart_h + 50
    canvas = np.full((h, w, 3), (24, 26, 32), dtype=np.uint8)

    cv2.putText(
        canvas,
        "Photogrammetric Produce Sizer & Quality Grading Summary",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.line(canvas, (24, 48), (w - 24, 48), (65, 70, 82), 1)

    headers = [
        ("Image", 24),
        ("Type", 300),
        ("Ref Mode", 385),
        ("px/mm", 515),
        ("Count", 615),
        ("Mean LxW (mm)", 705),
        ("Dominant Grade", 895),
    ]
    for title, x in headers:
        cv2.putText(
            canvas, title, (x, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (175, 190, 210), 1, cv2.LINE_AA
        )

    all_ripeness: dict[str, int] = {}
    all_grades: dict[str, int] = {}

    for idx, r in enumerate(results):
        y = 106 + idx * row_h
        if idx % 2 == 0:
            cv2.rectangle(canvas, (20, y - 22), (w - 20, y + 8), (32, 35, 42), -1)

        for k, v in r.counts_by_ripeness.items():
            all_ripeness[k] = all_ripeness.get(k, 0) + v
        for k, v in r.counts_by_grade.items():
            all_grades[k] = all_grades.get(k, 0) + v

        if r.items:
            ml = float(np.mean([it.length_mm for it in r.items]))
            mw = float(np.mean([it.width_mm for it in r.items]))
            lxw = f"{ml:.1f} x {mw:.1f}"
            top_grd = max(r.counts_by_grade.items(), key=lambda kv: kv[1])[0]
        else:
            lxw = "-"
            top_grd = "-"

        fname = r.filename[:28] + (".." if len(r.filename) > 28 else "")
        vals = [
            (fname, 24, (235, 238, 242)),
            (r.produce_type.upper(), 300, (120, 220, 255)),
            (r.reference.method, 385, (205, 210, 218)),
            (f"{r.reference.px_per_mm:.2f}", 515, (220, 224, 230)),
            (str(len(r.items)), 625, (90, 230, 130)),
            (lxw, 705, (240, 220, 130)),
            (top_grd[:20], 895, (140, 225, 160)),
        ]
        for txt, x, col in vals:
            cv2.putText(canvas, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)

    # Bar chart section: Ripeness Breakdown (left) & Quality Grades (right)
    cy0 = table_h + 16
    cv2.line(canvas, (24, cy0 - 10), (w - 24, cy0 - 10), (65, 70, 82), 1)
    cv2.putText(
        canvas,
        "Batch Ripeness Distribution",
        (24, cy0 + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 220, 232),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Batch Quality Grade Distribution",
        (560, cy0 + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 220, 232),
        1,
        cv2.LINE_AA,
    )

    def _draw_mini_bars(x0: int, width_box: int, data: dict[str, int], color: tuple[int, int, int]) -> None:
        if not data:
            return
        items_sorted = sorted(data.items(), key=lambda kv: kv[1], reverse=True)[:5]
        max_v = max(v for _, v in items_sorted)
        chart_top = cy0 + 48
        chart_bot = h - 52
        usable_h = max(40, chart_bot - chart_top)
        cv2.line(canvas, (x0, chart_bot), (x0 + width_box, chart_bot), (110, 118, 130), 1)
        slot = width_box // max(1, len(items_sorted))
        bw = max(20, min(46, slot // 2))
        for i, (k, v) in enumerate(items_sorted):
            bx = x0 + i * slot + 12
            bh = int((v / float(max(1, max_v))) * usable_h)
            cv2.rectangle(canvas, (bx, chart_bot - bh), (bx + bw, chart_bot), color, -1)
            cv2.putText(
                canvas, str(v), (bx + 4, chart_bot - bh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1
            )
            short_lbl = k.split(" (")[0][:11]
            cv2.putText(
                canvas, short_lbl, (bx - 4, chart_bot + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 198, 208), 1
            )

    _draw_mini_bars(28, 480, all_ripeness, (85, 215, 135))
    _draw_mini_bars(560, 480, all_grades, (245, 180, 65))
    return canvas
