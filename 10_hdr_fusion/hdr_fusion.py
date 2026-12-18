"""Core multi-exposure HDR fusion pipeline with ghost removal and tone mapping."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


@dataclass
class HDRConfig:
    """Configuration for multi-exposure HDR fusion."""

    tonemap: str = "reinhard"  # "reinhard", "aces", or "drago"
    gamma: float = 2.2
    key: float = 0.18
    saturation: float = 1.12
    align: bool = True
    deghost: bool = True
    ghost_threshold: float = 0.22


@dataclass
class HDRResult:
    """Merged HDR radiance, tone-mapped output, and quality metrics."""

    bracket_name: str
    frame_paths: list[Path]
    exposure_times: list[float]
    tonemap_method: str
    dynamic_range_ev: float
    clipped_before_pct: float
    clipped_after_pct: float
    ghost_pixel_pct: float
    frames_bgr: list[np.ndarray]
    mid_frame_bgr: np.ndarray
    hdr_radiance: np.ndarray
    tonemapped_bgr: np.ndarray
    ghost_mask: np.ndarray

    def to_dict(self) -> dict:
        """Convert bracket metrics into a JSON-serializable dictionary."""
        h, w = self.tonemapped_bgr.shape[:2]
        return {
            "bracket": self.bracket_name,
            "width": int(w),
            "height": int(h),
            "frame_count": len(self.frame_paths),
            "exposures_s": [round(float(t), 5) for t in self.exposure_times],
            "tonemap": self.tonemap_method,
            "dynamic_range_ev": round(float(self.dynamic_range_ev), 2),
            "clipped_before_pct": round(float(self.clipped_before_pct), 2),
            "clipped_after_pct": round(float(self.clipped_after_pct), 2),
            "ghost_pixel_pct": round(float(self.ghost_pixel_pct), 2),
        }


def _parse_exposure_from_exif(path: Path) -> Optional[float]:
    """Read ExposureTime (tag 33434) from EXIF metadata if available."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if exif and 33434 in exif:
                val = exif[33434]
                if isinstance(val, tuple) and len(val) == 2 and val[1] != 0:
                    return float(val[0]) / float(val[1])
                return float(val)
    except Exception:
        return None
    return None


def _parse_exposure_from_name(path: Path) -> Optional[float]:
    """Parse floating-point shutter duration from filename (e.g., img_0.033.jpg)."""
    matches = re.findall(r"(\d+(?:\.\d+)?)", path.stem)
    if not matches:
        return None
    try:
        val = float(matches[-1])
        return val if val > 0 else None
    except ValueError:
        return None


def load_bracket(
    bracket_dir: Path | str, align: bool = True
) -> tuple[list[Path], list[np.ndarray], list[float]]:
    """Load and exposure-sort an image bracket from a directory."""
    bdir = Path(bracket_dir)
    if not bdir.is_dir():
        raise FileNotFoundError(f"Bracket directory not found: {bdir}")

    entries: list[tuple[Path, float]] = []
    exp_json = bdir / "exposures.json"
    list_txt = bdir / "list.txt"

    if exp_json.exists():
        raw_list = json.loads(exp_json.read_text(encoding="utf-8"))
        for item in raw_list:
            fpath = bdir / item["file"]
            entries.append((fpath, float(item["exposure_s"])))
    elif list_txt.exists():
        for line in list_txt.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and not parts[0].startswith("#"):
                fpath = bdir / parts[0]
                if fpath.exists():
                    val = float(parts[1])
                    entries.append((fpath, 1.0 / val if val > 0 else 1.0))
    else:
        for p in sorted(bdir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                t = _parse_exposure_from_exif(p) or _parse_exposure_from_name(p)
                if t is None:
                    raise ValueError(
                        f"Cannot determine exposure time for {p.name}; add exposures.json."
                    )
                entries.append((p, t))

    if len(entries) < 2:
        raise ValueError(f"Bracket {bdir.name} needs at least 2 images, found {len(entries)}.")

    entries.sort(key=lambda item: item[1])
    paths = [p for p, _ in entries]
    times = [t for _, t in entries]

    frames: list[np.ndarray] = []
    base_shape = None
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"Failed to read bracket image: {p}")
        if base_shape is None:
            base_shape = img.shape[:2]
        elif img.shape[:2] != base_shape:
            raise ValueError(f"Dimension mismatch in {p.name}: {img.shape[:2]} != {base_shape}")
        frames.append(img)

    if align:
        aligned = [f.copy() for f in frames]
        cv2.createAlignMTB().process(frames, aligned)
        frames = aligned

    return paths, frames, times


def linearize_frame(bgr_u8: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """Normalize 8-bit BGR image to [0, 1] and undo display gamma."""
    norm = bgr_u8.astype(np.float32) / 255.0
    return np.power(np.clip(norm, 0.0, 1.0), gamma).astype(np.float32)


def _hat_weight(z: np.ndarray) -> np.ndarray:
    """Smooth mid-tone Gaussian weight zeroing clipped shadows and highlights."""
    w = np.exp(-((z - 0.5) ** 2) / (2.0 * (0.22 ** 2))).astype(np.float32)
    w[(z < 0.015) | (z > 0.985)] = 0.0
    return w


def _fit_empirical_mapping(
    ref_norm: np.ndarray, target_norm: np.ndarray, num_bins: int = 32
) -> np.ndarray:
    """Predict target frame from ref frame via a monotonic per-channel empirical curve."""
    h, w, _ = ref_norm.shape
    step = max(1, (h * w) // 25000)
    r_samp = ref_norm.reshape(-1, 3)[::step]
    t_samp = target_norm.reshape(-1, 3)[::step]

    edges = np.linspace(0.0, 0.96, num_bins + 1, dtype=np.float32)
    expected = np.empty_like(ref_norm)

    for c in range(3):
        rc = r_samp[:, c]
        tc = t_samp[:, c]
        xs = [0.0]
        ys = [0.0]
        for b in range(num_bins):
            mask = (rc >= edges[b]) & (rc < edges[b + 1])
            if int(np.sum(mask)) >= 25:
                xs.append(float(0.5 * (edges[b] + edges[b + 1])))
                ys.append(float(np.median(tc[mask])))
        xs.append(1.0)
        ys.append(1.0)
        ys_mono = np.maximum.accumulate(np.array(ys, dtype=np.float32))
        expected[:, :, c] = np.interp(
            ref_norm[:, :, c], np.array(xs, dtype=np.float32), ys_mono
        )
    return np.clip(expected, 0.0, 1.0).astype(np.float32)


def merge_hdr_radiance(
    frames_bgr: list[np.ndarray],
    exposure_times: list[float],
    gamma: float = 2.2,
    deghost: bool = True,
    ghost_threshold: float = 0.22,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge linearized exposure frames into float32 HDR radiance and return (radiance, ghost_mask)."""
    n = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    norms = [f.astype(np.float32) / 255.0 for f in frames_bgr]
    linears = [np.power(np.clip(z, 0.0, 1.0), gamma).astype(np.float32) for z in norms]

    ref_idx = n // 2
    ref_norm = norms[ref_idx]
    ref_lin = linears[ref_idx]
    ref_time = exposure_times[ref_idx]
    ref_mean = np.mean(ref_norm, axis=2)
    valid_ref = (ref_mean > 0.04) & (ref_mean < 0.94)

    union_ghost = np.zeros((h, w), dtype=np.uint8)
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    num = np.zeros((h, w, 3), dtype=np.float32)
    den = np.zeros((h, w, 3), dtype=np.float32)

    for idx, (norm_i, lin_i, t_i) in enumerate(zip(norms, linears, exposure_times)):
        w_i = _hat_weight(norm_i)

        # Tiny fallback weights on darkest/brightest frames ensure extreme highlights/shadows stay defined
        if idx == 0:
            w_i = np.where(norm_i >= 0.985, np.maximum(w_i, 1e-4), w_i)
        if idx == n - 1:
            w_i = np.where(norm_i <= 0.015, np.maximum(w_i, 1e-4), w_i)

        if deghost and idx != ref_idx:
            expected_srgb = _fit_empirical_mapping(ref_norm, norm_i)
            actual_min = np.min(norm_i, axis=2)
            diff = np.mean(np.abs(norm_i - expected_srgb), axis=2)

            midtone_ghost = (diff > min(ghost_threshold, 0.14)) & valid_ref
            # Only in brighter frames (t_i > ref_time) must already-clipped highlights stay bright
            if t_i > ref_time:
                bright_occlusion = (ref_mean >= 0.95) & (actual_min < 0.84)
            else:
                bright_occlusion = np.zeros((h, w), dtype=bool)
            raw_ghost = (midtone_ghost | bright_occlusion).astype(np.uint8) * 255
            if np.any(raw_ghost):
                dilated = cv2.dilate(raw_ghost, dilate_k, iterations=1)
                union_ghost = cv2.bitwise_or(union_ghost, dilated)
                ghost_prob = cv2.GaussianBlur(
                    dilated.astype(np.float32) / 255.0, (21, 21), 5.0
                )
                w_i = w_i * (1.0 - np.clip(ghost_prob, 0.0, 1.0)[:, :, None])

        irradiance_i = lin_i / max(float(t_i), 1e-6)
        num += w_i * irradiance_i
        den += w_i

    # Final safety fallback using middle exposure if any pixel had zero total weight
    fallback_irrad = ref_lin / max(float(ref_time), 1e-6)
    zero_mask = den < 1e-7
    radiance = np.where(zero_mask, fallback_irrad, num / np.maximum(den, 1e-7))
    return np.maximum(radiance, 0.0).astype(np.float32), union_ghost


def _compute_luminance(bgr: np.ndarray) -> np.ndarray:
    """Rec.709 luminance for float32 BGR radiance."""
    return (
        0.0722 * bgr[:, :, 0] + 0.7152 * bgr[:, :, 1] + 0.2126 * bgr[:, :, 2]
    ).astype(np.float32)


def tonemap_hdr(
    radiance: np.ndarray,
    method: str = "reinhard",
    key: float = 0.18,
    saturation: float = 1.12,
    gamma: float = 2.2,
) -> np.ndarray:
    """Tone-map float32 HDR radiance into displayable 8-bit BGR sRGB."""
    L_w = np.maximum(_compute_luminance(radiance), 1e-6)
    L_avg = float(np.exp(np.mean(np.log(L_w + 1e-4))))

    if method == "reinhard":
        L = (key / max(L_avg, 1e-6)) * L_w
        L_white = float(np.percentile(L, 99.5))
        L_d = (L * (1.0 + L / max(L_white ** 2, 1e-6))) / (1.0 + L)

        # Gentle local detail enhancement via bilateral base/detail split in log space
        log_L = np.log(L_w + 1e-4)
        base_log = cv2.bilateralFilter(log_L, d=9, sigmaColor=0.6, sigmaSpace=12.0)
        detail = np.clip(log_L - base_log, -0.8, 0.8)
        L_d = np.clip(L_d * np.exp(0.15 * detail), 0.0, 1.0)

        scale = (L_d / L_w)[:, :, None]
        ldr_lin = np.clip(radiance * scale, 0.0, 1.0)
        srgb = np.power(ldr_lin, 1.0 / max(gamma, 0.1))
        out = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)

    elif method == "aces":
        x = (0.35 / max(L_avg, 1e-6)) * radiance
        ldr_lin = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
        ldr_lin = np.clip(ldr_lin, 0.0, 1.0)
        srgb = np.power(ldr_lin, 1.0 / max(gamma, 0.1))
        out = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)

    elif method == "drago":
        tm = cv2.createTonemapDrago(gamma=gamma, saturation=saturation, bias=0.85)
        res = tm.process(np.maximum(radiance, 1e-6))
        res = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=0.0)
        hi = float(np.percentile(res, 99.8))
        if hi > 1e-4:
            res = res / hi
        return np.clip(np.round(np.clip(res, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    else:
        raise ValueError(f"Unsupported tone mapper: {method}")

    if abs(saturation - 1.0) > 1e-3:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


def _clipped_pct(bgr_u8: np.ndarray) -> float:
    """Percentage of pixels clipped to deep shadows (<5) or blown highlights (>250) in all channels."""
    dark = np.all(bgr_u8 < 5, axis=2)
    bright = np.all(bgr_u8 > 250, axis=2)
    return 100.0 * float(np.mean(dark | bright))


def fuse_bracket(
    bracket_dir: Path | str, config: Optional[HDRConfig] = None
) -> HDRResult:
    """Run the complete HDR fusion pipeline on a directory of exposure frames."""
    cfg = config or HDRConfig()
    bdir = Path(bracket_dir)
    paths, frames, times = load_bracket(bdir, align=cfg.align)

    radiance, ghost_mask = merge_hdr_radiance(
        frames_bgr=frames,
        exposure_times=times,
        gamma=cfg.gamma,
        deghost=cfg.deghost,
        ghost_threshold=cfg.ghost_threshold,
    )
    tonemapped = tonemap_hdr(
        radiance=radiance,
        method=cfg.tonemap,
        key=cfg.key,
        saturation=cfg.saturation,
        gamma=cfg.gamma,
    )

    L_w = _compute_luminance(radiance)
    p_hi = float(np.percentile(L_w, 99.5))
    p_lo = max(float(np.percentile(L_w, 0.5)), 1e-6)
    dr_ev = float(np.log2(max(p_hi / p_lo, 1.0)))

    mid_frame = frames[len(frames) // 2]
    clip_before = _clipped_pct(mid_frame)
    clip_after = _clipped_pct(tonemapped)
    ghost_pct = 100.0 * float(np.mean(ghost_mask > 0))

    return HDRResult(
        bracket_name=bdir.name,
        frame_paths=paths,
        exposure_times=times,
        tonemap_method=cfg.tonemap,
        dynamic_range_ev=dr_ev,
        clipped_before_pct=clip_before,
        clipped_after_pct=clip_after,
        ghost_pixel_pct=ghost_pct,
        frames_bgr=frames,
        mid_frame_bgr=mid_frame,
        hdr_radiance=radiance,
        tonemapped_bgr=tonemapped,
        ghost_mask=ghost_mask,
    )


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


def render_comparison_grid(result: HDRResult) -> np.ndarray:
    """Render input exposure strip above a Before (Mid-Exposure) vs After (HDR) comparison."""
    total_w = 1200
    n = len(result.frames_bgr)
    thumb_w = total_w // n
    thumb_h = max(180, min(260, int(round(thumb_w * (result.mid_frame_bgr.shape[0] / float(result.mid_frame_bgr.shape[1]))))))

    thumbs = []
    for idx, (frame, t_s) in enumerate(zip(result.frames_bgr, result.exposure_times)):
        box = _letterbox_to_box(frame, thumb_w, thumb_h)
        hdr = np.full((28, thumb_w, 3), (20, 22, 26), dtype=np.uint8)
        tag = f"{t_s:.3g}s" + (" [REF]" if idx == n // 2 else "")
        color = (0, 215, 255) if idx == n // 2 else (230, 234, 238)
        cv2.putText(hdr, tag, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        thumbs.append(np.vstack([hdr, box]))

    top_strip = np.hstack(thumbs)
    if top_strip.shape[1] < total_w:
        pad = np.full((top_strip.shape[0], total_w - top_strip.shape[1], 3), (20, 22, 26), dtype=np.uint8)
        top_strip = np.hstack([top_strip, pad])

    half_w = total_w // 2
    main_h = max(320, min(520, int(round(half_w * (result.tonemapped_bgr.shape[0] / float(result.tonemapped_bgr.shape[1]))))))

    left = _letterbox_to_box(result.mid_frame_bgr, half_w, main_h)
    right = _letterbox_to_box(result.tonemapped_bgr, half_w, main_h)

    lhdr = np.full((34, half_w, 3), (22, 24, 28), dtype=np.uint8)
    rhdr = np.full((34, half_w, 3), (22, 24, 28), dtype=np.uint8)
    mid_t = result.exposure_times[n // 2]
    cv2.putText(lhdr, f"Before: Single Mid-Exposure ({mid_t:.3g}s)", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 190, 205), 1, cv2.LINE_AA)
    cv2.putText(rhdr, f"After: Merged HDR ({result.tonemap_method})", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 225, 130), 1, cv2.LINE_AA)

    bottom_row = np.hstack([np.vstack([lhdr, left]), np.vstack([rhdr, right])])

    banner = np.full((42, total_w, 3), (16, 18, 22), dtype=np.uint8)
    metrics_txt = (
        f"{result.bracket_name}  |  DR: {result.dynamic_range_ev:.1f} EV  |  "
        f"Clipped: {result.clipped_before_pct:.1f}% -> {result.clipped_after_pct:.1f}%  |  "
        f"Ghost Masked: {result.ghost_pixel_pct:.1f}%"
    )
    cv2.putText(banner, metrics_txt, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 242, 245), 1, cv2.LINE_AA)
    return np.vstack([banner, top_strip, bottom_row])


def render_ghost_comparison(
    no_deghost: HDRResult, with_deghost: HDRResult
) -> np.ndarray:
    """Render 3-panel visual comparing merge without ghost removal, motion mask, and with removal."""
    panel_w = 420
    h, w = with_deghost.tonemapped_bgr.shape[:2]
    panel_h = max(280, min(460, int(round(panel_w * (h / float(w))))))

    mask_vis = with_deghost.mid_frame_bgr.copy()
    red_overlay = mask_vis.copy()
    red_overlay[with_deghost.ghost_mask > 0] = (40, 50, 240)
    mask_vis = cv2.addWeighted(red_overlay, 0.65, mask_vis, 0.35, 0.0)

    panels = [
        ("1. Without Ghost Removal", no_deghost.tonemapped_bgr, (80, 140, 255)),
        (f"2. Motion Mask ({with_deghost.ghost_pixel_pct:.1f}%)", mask_vis, (0, 215, 255)),
        ("3. With Ghost Removal", with_deghost.tonemapped_bgr, (80, 225, 130)),
    ]

    cols = []
    for title, img, color in panels:
        box = _letterbox_to_box(img, panel_w, panel_h)
        hdr = np.full((34, panel_w, 3), (22, 24, 28), dtype=np.uint8)
        cv2.putText(hdr, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)
        cols.append(np.vstack([hdr, box]))
    return np.hstack(cols)
