"""Core mini-ISP pipeline: Black-Level, Demosaic, White Balance, Gamma, and JPEG comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

BAYER_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")

# Standard top-left 2x2 Bayer layout -> OpenCV cvtColor flag (OpenCV names by 2nd row/col)
OPENCV_BAYER_CODES = {
    "RGGB": cv2.COLOR_BayerBG2RGB_EA,
    "BGGR": cv2.COLOR_BayerRG2RGB_EA,
    "GRBG": cv2.COLOR_BayerGB2RGB_EA,
    "GBRG": cv2.COLOR_BayerGR2RGB_EA,
}

# Offsets (r_mod, c_mod) within a 2x2 Bayer tile for R, G1, G2, B
BAYER_OFFSETS = {
    "RGGB": {"R": (0, 0), "G": [(0, 1), (1, 0)], "B": (1, 1)},
    "BGGR": {"R": (1, 1), "G": [(0, 1), (1, 0)], "B": (0, 0)},
    "GRBG": {"R": (0, 1), "G": [(0, 0), (1, 1)], "B": (1, 0)},
    "GBRG": {"R": (1, 0), "G": [(0, 0), (1, 1)], "B": (0, 1)},
}


@dataclass
class ISPConfig:
    """Configuration for the 4-stage mini-ISP pipeline."""

    bayer_pattern: str = "RGGB"
    bit_depth: Optional[int] = None
    black_level: Optional[float] = None  # <0 triggers 0.2th-percentile auto-estimation
    demosaic_method: str = "opencv_ea"  # "opencv_ea" or "bilinear"
    wb_mode: str = "gray_world"  # "gray_world", "white_patch", or "manual"
    wb_gains: tuple[float, float, float] = (1.6, 1.0, 1.3)
    exposure_ev: float = 0.0
    gamma: float = 2.2


@dataclass
class ISPResult:
    """All intermediate and final outputs from running the mini-ISP."""

    input_path: Path
    bayer_pattern: str
    bit_depth: int
    black_level: float
    demosaic_method: str
    wb_mode: str
    wb_gains: tuple[float, float, float]
    exposure_ev: float
    gamma: float
    is_simulated_bayer: bool
    raw_mosaic: np.ndarray  # float32 original raw counts
    stage_black_level: np.ndarray  # float32 [0, 1] 2D mosaic
    stage_demosaic_rgb: np.ndarray  # float32 [0, 1] RGB linear
    stage_wb_rgb: np.ndarray  # float32 [0, 1] RGB linear
    stage_gamma_bgr: np.ndarray  # uint8 BGR sRGB
    reference_bgr: Optional[np.ndarray] = None
    psnr_db: Optional[float] = None
    rmse: Optional[float] = None

    def to_dict(self) -> dict:
        """Convert summary metrics to a JSON-serializable dictionary."""
        h, w = self.stage_gamma_bgr.shape[:2]
        data = {
            "input": str(self.input_path),
            "width": int(w),
            "height": int(h),
            "bayer_pattern": self.bayer_pattern,
            "bit_depth": int(self.bit_depth),
            "black_level": round(float(self.black_level), 2),
            "is_simulated_bayer": self.is_simulated_bayer,
            "demosaic_method": self.demosaic_method,
            "wb_mode": self.wb_mode,
            "wb_gains": [round(float(g), 4) for g in self.wb_gains],
            "exposure_ev": round(float(self.exposure_ev), 2),
            "gamma": round(float(self.gamma), 2),
        }
        if self.psnr_db is not None:
            data["psnr_db"] = round(float(self.psnr_db), 2)
        if self.rmse is not None:
            data["rmse"] = round(float(self.rmse), 2)
        return data


def _bayer_masks(
    height: int, width: int, pattern: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build boolean masks (R, G, B) for the given Bayer CFA pattern."""
    pat = pattern.upper()
    if pat not in BAYER_OFFSETS:
        raise ValueError(f"Unsupported Bayer pattern: {pattern}")

    spec = BAYER_OFFSETS[pat]
    r_mask = np.zeros((height, width), dtype=bool)
    g_mask = np.zeros((height, width), dtype=bool)
    b_mask = np.zeros((height, width), dtype=bool)

    rr, rc = spec["R"]
    r_mask[rr::2, rc::2] = True
    for gr, gc in spec["G"]:
        g_mask[gr::2, gc::2] = True
    br, bc = spec["B"]
    b_mask[br::2, bc::2] = True
    return r_mask, g_mask, b_mask


def simulate_bayer_from_rgb(
    bgr_u8: np.ndarray,
    bayer_pattern: str = "RGGB",
    bit_depth: int = 12,
    black_level: float = 64.0,
    sensor_gains: tuple[float, float, float] = (0.62, 1.0, 0.78),
    noise_std: float = 2.0,
    olpf_sigma: float = 0.55,
    seed: int = 42,
) -> np.ndarray:
    """Simulate a realistic RAW Bayer mosaic (uint16) from an 8-bit BGR sRGB photo."""
    rgb_srgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb_lin = np.power(np.clip(rgb_srgb, 0.0, 1.0), 2.2)
    if olpf_sigma > 0:
        rgb_lin = cv2.GaussianBlur(rgb_lin, (3, 3), olpf_sigma)

    gains = np.array(sensor_gains, dtype=np.float32).reshape(1, 1, 3)
    rgb_sensor = np.clip(rgb_lin * gains, 0.0, 1.0)

    h, w = bgr_u8.shape[:2]
    r_mask, g_mask, b_mask = _bayer_masks(h, w, bayer_pattern)

    mosaic = np.zeros((h, w), dtype=np.float32)
    mosaic[r_mask] = rgb_sensor[:, :, 0][r_mask]
    mosaic[g_mask] = rgb_sensor[:, :, 1][g_mask]
    mosaic[b_mask] = rgb_sensor[:, :, 2][b_mask]

    max_val = float((1 << bit_depth) - 1)
    span = max(max_val - black_level, 1.0)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_std, size=(h, w)).astype(np.float32) if noise_std > 0 else 0.0

    raw_counts = mosaic * span + black_level + noise
    return np.clip(np.round(raw_counts), 0, max_val).astype(np.uint16)


def load_bayer_input(
    path: Path | str,
    bayer_pattern: Optional[str] = None,
    bit_depth: Optional[int] = None,
    black_level: Optional[float] = None,
    ref_jpeg_path: Optional[Path | str] = None,
) -> tuple[np.ndarray, int, str, float, Optional[np.ndarray], bool]:
    """Load a RAW/Bayer file or simulate Bayer from an RGB image.

    Returns (raw_f32, bit_depth, bayer_pattern, black_level, reference_bgr, is_simulated).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")

    meta: dict = {}
    meta_path = p.with_suffix(".meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    chosen_bayer = (bayer_pattern or meta.get("bayer_pattern") or "RGGB").upper()
    chosen_bits = bit_depth if bit_depth is not None else meta.get("bit_depth")
    chosen_bl = black_level if black_level is not None else meta.get("black_level")

    ref_bgr: Optional[np.ndarray] = None
    if ref_jpeg_path is not None:
        ref_bgr = cv2.imread(str(ref_jpeg_path))
    elif "reference_jpeg" in meta:
        cand = p.parent / meta["reference_jpeg"]
        if cand.exists():
            ref_bgr = cv2.imread(str(cand))
    else:
        sibling_ref = p.parent / f"{p.stem}_ref.jpg"
        if sibling_ref.exists():
            ref_bgr = cv2.imread(str(sibling_ref))

    if p.suffix.lower() == ".npy":
        arr = np.load(str(p))
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array in {p.name}, got shape {arr.shape}")
        raw_f32 = arr.astype(np.float32)
        if chosen_bits is None:
            vmax = float(np.max(raw_f32))
            chosen_bits = (
                10
                if vmax <= 1023
                else (12 if vmax <= 4095 else (14 if vmax <= 16383 else 16))
            )
        if chosen_bl is None:
            chosen_bl = 0.0 if chosen_bits <= 10 else 64.0
        return raw_f32, int(chosen_bits), chosen_bayer, float(chosen_bl), ref_bgr, False

    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not decode image: {p}")

    if img.ndim == 2:
        raw_f32 = img.astype(np.float32)
        if chosen_bits is None:
            vmax = float(np.max(raw_f32))
            if img.dtype == np.uint8:
                chosen_bits = 8
            elif vmax <= 1023:
                chosen_bits = 10
            elif vmax <= 4095:
                chosen_bits = 12
            elif vmax <= 16383:
                chosen_bits = 14
            else:
                chosen_bits = 16
        if chosen_bl is None:
            chosen_bl = 0.0 if chosen_bits <= 10 else 64.0
        return raw_f32, int(chosen_bits), chosen_bayer, float(chosen_bl), ref_bgr, False

    # 3-channel photo -> keep camera JPEG as reference and simulate 12-bit Bayer capture
    bgr_u8 = img[:, :, :3] if img.shape[2] == 4 else img
    if ref_bgr is None:
        ref_bgr = bgr_u8.copy()
    sim_bits = int(chosen_bits) if chosen_bits is not None else 12
    sim_bl = float(chosen_bl) if chosen_bl is not None else 64.0
    sim_raw = simulate_bayer_from_rgb(
        bgr_u8,
        bayer_pattern=chosen_bayer,
        bit_depth=sim_bits,
        black_level=sim_bl,
    )
    return sim_raw.astype(np.float32), sim_bits, chosen_bayer, sim_bl, ref_bgr, True


def apply_black_level(
    raw_f32: np.ndarray, bit_depth: int, black_level: float
) -> tuple[np.ndarray, float]:
    """Subtract black level offset and normalize mosaic to [0.0, 1.0]."""
    used_bl = (
        float(np.percentile(raw_f32, 0.2)) if black_level < 0 else float(black_level)
    )
    max_val = float((1 << bit_depth) - 1)
    denom = max(max_val - used_bl, 1.0)
    norm = np.clip((raw_f32 - used_bl) / denom, 0.0, 1.0).astype(np.float32)
    return norm, used_bl


def demosaic_bayer(
    norm_raw: np.ndarray, bayer_pattern: str, method: str = "opencv_ea"
) -> np.ndarray:
    """Convert 1-channel normalized Bayer mosaic [0, 1] into linear RGB [0, 1]."""
    pat = bayer_pattern.upper()
    if method == "opencv_ea":
        if pat not in OPENCV_BAYER_CODES:
            raise ValueError(f"Unsupported Bayer pattern: {bayer_pattern}")
        u16 = np.clip(np.round(norm_raw * 65535.0), 0, 65535).astype(np.uint16)
        rgb_u16 = cv2.cvtColor(u16, OPENCV_BAYER_CODES[pat])
        return (rgb_u16.astype(np.float32) / 65535.0).clip(0.0, 1.0)

    if method == "bilinear":
        h, w = norm_raw.shape[:2]
        r_mask, g_mask, b_mask = _bayer_masks(h, w, pat)
        kernel = np.array(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float32
        )
        channels = []
        for mask in (r_mask, g_mask, b_mask):
            m_f32 = mask.astype(np.float32)
            num = cv2.filter2D(norm_raw * m_f32, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
            den = cv2.filter2D(m_f32, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
            interp = num / np.maximum(den, 1e-6)
            exact = np.where(mask, norm_raw, interp)
            channels.append(exact)
        return np.clip(np.stack(channels, axis=-1), 0.0, 1.0).astype(np.float32)

    raise ValueError(f"Unsupported demosaic method: {method}")


def apply_white_balance(
    rgb_lin: np.ndarray,
    mode: str = "gray_world",
    manual_gains: tuple[float, float, float] = (1.6, 1.0, 1.3),
    exposure_ev: float = 0.0,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Apply channel-wise white balance gains and EV exposure scaling."""
    r = rgb_lin[:, :, 0]
    g = rgb_lin[:, :, 1]
    b = rgb_lin[:, :, 2]

    if mode == "gray_world":
        mr = max(float(np.mean(r)), 1e-5)
        mg = max(float(np.mean(g)), 1e-5)
        mb = max(float(np.mean(b)), 1e-5)
        gains = (
            float(np.clip(mg / mr, 0.4, 4.0)),
            1.0,
            float(np.clip(mg / mb, 0.4, 4.0)),
        )
    elif mode == "white_patch":
        pr = max(float(np.percentile(r, 99.5)), 1e-5)
        pg = max(float(np.percentile(g, 99.5)), 1e-5)
        pb = max(float(np.percentile(b, 99.5)), 1e-5)
        gains = (
            float(np.clip(pg / pr, 0.4, 4.0)),
            1.0,
            float(np.clip(pg / pb, 0.4, 4.0)),
        )
    elif mode == "manual":
        gains = tuple(float(x) for x in manual_gains)
    else:
        raise ValueError(f"Unsupported white balance mode: {mode}")

    ev_scale = float(2.0 ** exposure_ev)
    gain_arr = np.array(gains, dtype=np.float32).reshape(1, 1, 3) * ev_scale
    balanced = np.clip(rgb_lin * gain_arr, 0.0, 1.0).astype(np.float32)
    return balanced, gains


def apply_gamma(rgb_lin: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """Apply display gamma curve and convert linear RGB [0, 1] to BGR uint8."""
    g = max(float(gamma), 0.1)
    srgb = np.power(np.clip(rgb_lin, 0.0, 1.0), 1.0 / g)
    u8_rgb = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2BGR)


def linear_rgb_to_preview_bgr(rgb_lin: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0, 1] directly to BGR uint8 (showing un-gamma'd dark look)."""
    u8_rgb = np.clip(np.round(np.clip(rgb_lin, 0.0, 1.0) * 255.0), 0, 255).astype(
        np.uint8
    )
    return cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2BGR)


def compute_image_metrics(
    img_a_bgr: np.ndarray, img_b_bgr: np.ndarray
) -> tuple[float, float]:
    """Compute PSNR (dB) and RMSE (0..255 scale) between two BGR uint8 images."""
    if img_a_bgr.shape[:2] != img_b_bgr.shape[:2]:
        img_b_bgr = cv2.resize(
            img_b_bgr,
            (img_a_bgr.shape[1], img_a_bgr.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    diff = img_a_bgr.astype(np.float64) - img_b_bgr.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    psnr = 99.9 if mse < 1e-9 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return psnr, rmse


def run_isp(
    input_path: Path | str,
    config: Optional[ISPConfig] = None,
    ref_jpeg_path: Optional[Path | str] = None,
) -> ISPResult:
    """Execute the complete mini-ISP pipeline on a RAW, Bayer, or RGB file."""
    cfg = config or ISPConfig()
    path = Path(input_path)

    raw_f32, det_bits, det_bayer, det_bl, ref_bgr, is_sim = load_bayer_input(
        path=path,
        bayer_pattern=cfg.bayer_pattern if config is not None else None,
        bit_depth=cfg.bit_depth,
        black_level=cfg.black_level,
        ref_jpeg_path=ref_jpeg_path,
    )

    norm_bl, used_bl = apply_black_level(raw_f32, det_bits, det_bl)
    demosaiced = demosaic_bayer(norm_bl, det_bayer, method=cfg.demosaic_method)
    wb_rgb, used_gains = apply_white_balance(
        demosaiced,
        mode=cfg.wb_mode,
        manual_gains=cfg.wb_gains,
        exposure_ev=cfg.exposure_ev,
    )
    gamma_bgr = apply_gamma(wb_rgb, gamma=cfg.gamma)

    psnr_db: Optional[float] = None
    rmse: Optional[float] = None
    if ref_bgr is not None:
        psnr_db, rmse = compute_image_metrics(gamma_bgr, ref_bgr)

    return ISPResult(
        input_path=path,
        bayer_pattern=det_bayer,
        bit_depth=det_bits,
        black_level=used_bl,
        demosaic_method=cfg.demosaic_method,
        wb_mode=cfg.wb_mode,
        wb_gains=used_gains,
        exposure_ev=cfg.exposure_ev,
        gamma=cfg.gamma,
        is_simulated_bayer=is_sim,
        raw_mosaic=raw_f32,
        stage_black_level=norm_bl,
        stage_demosaic_rgb=demosaiced,
        stage_wb_rgb=wb_rgb,
        stage_gamma_bgr=gamma_bgr,
        reference_bgr=ref_bgr,
        psnr_db=psnr_db,
        rmse=rmse,
    )


def render_raw_with_cfa_inset(
    mosaic_norm: np.ndarray, bayer_pattern: str
) -> np.ndarray:
    """Render normalized raw mosaic with an 8x color-coded Bayer CFA inset at bottom-right."""
    gray_u8 = np.clip(np.round(mosaic_norm * 255.0), 0, 255).astype(np.uint8)
    canvas = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    h, w = canvas.shape[:2]

    # Sample an even-aligned 24x24 crop near center for crisp CFA visualization
    patch_px = 24
    cy = ((h // 2 - patch_px // 2) // 2) * 2
    cx = ((w // 2 - patch_px // 2) // 2) * 2
    cy = max(0, min(h - patch_px, cy))
    cx = max(0, min(w - patch_px, cx))
    crop = mosaic_norm[cy : cy + patch_px, cx : cx + patch_px]

    r_m, g_m, b_m = _bayer_masks(patch_px, patch_px, bayer_pattern)
    cfa_rgb = np.zeros((patch_px, patch_px, 3), dtype=np.float32)
    # Apply gentle display lift on raw values so CFA colors are clearly visible in the zoom box
    vis = np.power(np.clip(crop, 0.0, 1.0), 1.0 / 1.8)
    cfa_rgb[:, :, 2][r_m] = vis[r_m]  # B/G/R -> R in index 2
    cfa_rgb[:, :, 1][g_m] = vis[g_m]
    cfa_rgb[:, :, 0][b_m] = vis[b_m]
    cfa_u8 = np.clip(np.round(cfa_rgb * 255.0), 0, 255).astype(np.uint8)

    inset_size = max(120, min(220, min(h, w) // 3))
    inset = cv2.resize(cfa_u8, (inset_size, inset_size), interpolation=cv2.INTER_NEAREST)

    x1 = w - 14
    y1 = h - 14
    x0 = x1 - inset_size
    y0 = y1 - inset_size
    if x0 > 14 and y0 > 38:
        canvas[y0:y1, x0:x1] = inset
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 215, 255), 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0 - 24), (x1, y0), (22, 24, 28), -1)
        cv2.putText(
            canvas,
            f"CFA Zoom ({bayer_pattern})",
            (x0 + 6, y0 - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _letterbox_panel(image: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize image preserving aspect ratio inside a fixed panel box."""
    h, w = image.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(
        image,
        (nw, nh),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )
    box = np.full((target_h, target_w, 3), (26, 28, 32), dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    box[y0 : y0 + nh, x0 : x0 + nw] = resized
    return box


def render_stage_grid(result: ISPResult) -> np.ndarray:
    """Render a 2x2 grid showing all 4 ISP pipeline stages with stacked titles."""
    s1 = render_raw_with_cfa_inset(result.stage_black_level, result.bayer_pattern)
    s2 = linear_rgb_to_preview_bgr(result.stage_demosaic_rgb)
    s3 = linear_rgb_to_preview_bgr(result.stage_wb_rgb)
    s4 = result.stage_gamma_bgr

    h, w = s4.shape[:2]
    panel_w = 600
    panel_h = max(340, min(600, int(round(panel_w * (h / float(w))))))

    wb_str = f"({result.wb_gains[0]:.2f}, {result.wb_gains[1]:.2f}, {result.wb_gains[2]:.2f})"
    panels = [
        (f"1. Raw Bayer + Black-Level ({result.bit_depth}-bit, BL={result.black_level:.0f})", s1),
        (f"2. Demosaiced Linear RGB ({result.demosaic_method})", s2),
        (f"3. White Balanced Linear RGB {wb_str}", s3),
        (f"4. Final sRGB (Gamma {result.gamma:.2f})", s4),
    ]

    styled = []
    for title, img in panels:
        framed = _letterbox_panel(img, panel_w, panel_h)
        header = np.full((34, panel_w, 3), (22, 24, 28), dtype=np.uint8)
        cv2.putText(
            header,
            title,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 242, 245),
            1,
            cv2.LINE_AA,
        )
        styled.append(np.vstack([header, framed]))

    return np.vstack([np.hstack([styled[0], styled[1]]), np.hstack([styled[2], styled[3]])])


def render_vs_jpeg(result: ISPResult, ref_bgr: np.ndarray) -> np.ndarray:
    """Render side-by-side comparison of Mini-ISP output vs Camera JPEG with PSNR/RMSE bar."""
    isp_img = result.stage_gamma_bgr
    psnr_db, rmse = compute_image_metrics(isp_img, ref_bgr)

    h, w = isp_img.shape[:2]
    panel_w = 560
    panel_h = max(320, min(580, int(round(panel_w * (h / float(w))))))

    left = _letterbox_panel(isp_img, panel_w, panel_h)
    right = _letterbox_panel(ref_bgr, panel_w, panel_h)

    lhdr = np.full((34, panel_w, 3), (22, 24, 28), dtype=np.uint8)
    rhdr = np.full((34, panel_w, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(lhdr, "Mini-ISP Output", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(rhdr, "Camera JPEG Reference", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 225, 130), 1, cv2.LINE_AA)

    body = np.hstack([np.vstack([lhdr, left]), np.vstack([rhdr, right])])
    top_bar = np.full((42, body.shape[1], 3), (16, 18, 22), dtype=np.uint8)
    wb_str = f"({result.wb_gains[0]:.2f}, {result.wb_gains[1]:.2f}, {result.wb_gains[2]:.2f})"
    metrics_text = (
        f"PSNR: {psnr_db:.2f} dB  |  RMSE: {rmse:.2f}  |  "
        f"WB Gains: {wb_str}  |  Gamma: {result.gamma:.2f}"
    )
    cv2.putText(
        top_bar,
        metrics_text,
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 242, 245),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([top_bar, body])
