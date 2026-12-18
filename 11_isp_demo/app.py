"""Interactive Streamlit web demo for Project #11: Build-Your-Own-ISP."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from isp import (
    BAYER_PATTERNS,
    ISPConfig,
    linear_rgb_to_preview_bgr,
    render_raw_with_cfa_inset,
    render_stage_grid,
    render_vs_jpeg,
    run_isp,
)

APP_DIR = Path(__file__).resolve().parent
INPUT_EXTS = {".pgm", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".npy"}

STAGE_DESCRIPTIONS = {
    0: "**Stage 0 — Raw Sensor Mosaic:** Single-channel Bayer CFA counts before black-level subtraction. Each pixel measures only R, G, or B.",
    1: "**Stage 1 — Black-Level Subtracted:** Sensor dark-current offset subtracted and pixel values normalized to `[0.0, 1.0]`.",
    2: "**Stage 2 — Demosaiced Linear RGB:** Missing R/G/B values interpolated per pixel; still looks dark and greenish until white-balanced and gamma-encoded.",
    3: "**Stage 3 — White Balanced (Linear RGB):** Channel gains neutralize sensor color cast so gray surfaces have equal R, G, and B energy.",
    4: "**Stage 4 — Gamma Corrected (sRGB):** Display gamma (`1 / gamma`) lifts midtones for human perception and standard displays.",
}


def _discover_bundled_files() -> dict[str, Path]:
    items: dict[str, Path] = {}
    for folder_name in ("real_photos", "samples"):
        folder = APP_DIR / folder_name
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if (
                p.is_file()
                and p.suffix.lower() in INPUT_EXTS
                and not p.stem.endswith("_ref")
            ):
                items[f"{folder_name}/{p.name}"] = p
    return items


def main() -> None:
    st.set_page_config(page_title="Build-Your-Own-ISP Demo", layout="wide")
    st.title("Build-Your-Own-ISP Demo")
    st.caption(
        "Step interactively through a 4-stage camera Image Signal Processor: "
        "Black-Level -> Demosaic -> White Balance -> Gamma."
    )

    bundled = _discover_bundled_files()

    with st.sidebar:
        st.header("1. Input Source")
        uploaded = st.file_uploader(
            "Upload RAW/Bayer (.pgm, .png, .npy) or JPEG",
            type=["pgm", "png", "jpg", "jpeg", "tiff", "tif", "npy"],
        )
        selected_key = None
        if bundled:
            selected_key = st.selectbox("Or choose bundled image", list(bundled.keys()))

        st.header("2. Sensor & ISP Controls")
        bayer_choice = st.selectbox("Bayer CFA Pattern", ["Auto (.meta/RGGB)", *BAYER_PATTERNS])
        demosaic_method = st.selectbox("Demosaicing", ["opencv_ea", "bilinear"])
        auto_bl = st.checkbox("Auto Black Level (from metadata/sensor)", value=True)
        black_level_val = None if auto_bl else st.slider("Manual Black Level", 0.0, 256.0, 64.0, 4.0)

        wb_mode = st.selectbox("White Balance", ["gray_world", "white_patch", "manual"])
        if wb_mode == "manual":
            r_gain = st.slider("Red Gain", 0.5, 3.0, 1.6, 0.05)
            g_gain = st.slider("Green Gain", 0.5, 2.0, 1.0, 0.05)
            b_gain = st.slider("Blue Gain", 0.5, 3.0, 1.3, 0.05)
            wb_gains = (r_gain, g_gain, b_gain)
        else:
            wb_gains = (1.6, 1.0, 1.3)

        exposure_ev = st.slider("Exposure (EV)", -2.0, 2.0, 0.0, 0.1)
        gamma = st.slider("Gamma", 1.0, 3.0, 2.2, 0.05)

    cfg = ISPConfig(
        bayer_pattern="" if bayer_choice.startswith("Auto") else bayer_choice,
        black_level=black_level_val,
        demosaic_method=demosaic_method,
        wb_mode=wb_mode,
        wb_gains=wb_gains,
        exposure_ev=exposure_ev,
        gamma=gamma,
    )

    if uploaded is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / uploaded.name
            tmp_path.write_bytes(uploaded.getbuffer())
            result = run_isp(tmp_path, config=cfg)
    elif selected_key is not None:
        result = run_isp(bundled[selected_key], config=cfg)
    else:
        st.warning("No bundled images found. Upload a RAW/Bayer or JPEG file in the sidebar.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Input Type", "Simulated Bayer" if result.is_simulated_bayer else f"RAW {result.bit_depth}-bit")
    c2.metric("Bayer / Black Level", f"{result.bayer_pattern} / {result.black_level:.0f}")
    c3.metric("WB Gains (R, G, B)", f"{result.wb_gains[0]:.2f}, {result.wb_gains[1]:.2f}, {result.wb_gains[2]:.2f}")
    if result.psnr_db is not None:
        c4.metric("vs. JPEG PSNR", f"{result.psnr_db:.2f} dB")
    else:
        c4.metric("Output Size", f"{result.stage_gamma_bgr.shape[1]}x{result.stage_gamma_bgr.shape[0]}")

    tab_slider, tab_grid, tab_jpeg = st.tabs(
        ["Interactive Stage Explorer", "Full 4-Stage Grid", "Side-by-Side vs. Camera JPEG"]
    )

    with tab_slider:
        stage_idx = st.select_slider(
            "Step through ISP pipeline stage",
            options=[0, 1, 2, 3, 4],
            value=4,
            format_func=lambda idx: {
                0: "0. Raw Mosaic",
                1: "1. Black-Level",
                2: "2. Demosaic",
                3: "3. White Balance",
                4: "4. Gamma sRGB",
            }[idx],
        )
        st.info(STAGE_DESCRIPTIONS[stage_idx])

        if stage_idx == 0:
            max_cnt = float((1 << result.bit_depth) - 1)
            raw_norm = np.clip(result.raw_mosaic / max(max_cnt, 1.0), 0.0, 1.0)
            vis_bgr = render_raw_with_cfa_inset(raw_norm, result.bayer_pattern)
        elif stage_idx == 1:
            vis_bgr = render_raw_with_cfa_inset(result.stage_black_level, result.bayer_pattern)
        elif stage_idx == 2:
            vis_bgr = linear_rgb_to_preview_bgr(result.stage_demosaic_rgb)
        elif stage_idx == 3:
            vis_bgr = linear_rgb_to_preview_bgr(result.stage_wb_rgb)
        else:
            vis_bgr = result.stage_gamma_bgr

        st.image(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    with tab_grid:
        grid_bgr = render_stage_grid(result)
        st.image(cv2.cvtColor(grid_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    with tab_jpeg:
        if result.reference_bgr is None:
            st.info(
                "No reference camera JPEG paired with this RAW file. "
                "Try one of the JPEG inputs or a bundled simulated-Bayer sample."
            )
        else:
            vs_bgr = render_vs_jpeg(result, result.reference_bgr)
            st.image(cv2.cvtColor(vs_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)


if __name__ == "__main__":
    main()
