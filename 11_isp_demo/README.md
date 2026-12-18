# Project #11: Build-Your-Own-ISP Demo

Interactive and CLI mini Image Signal Processor (ISP) that turns RAW or simulated-Bayer sensor mosaics into viewable sRGB images step by step (`Black-Level -> Demosaic -> White Balance -> Gamma`), with side-by-side camera JPEG comparison.

## ISP Pipeline Stages

1. **Raw Bayer CFA Mosaic + Black-Level Subtraction**: Loads 10/12/16-bit Bayer mosaics (or simulates a 12-bit Bayer capture from an RGB photo), subtracts sensor dark-current offset, and normalizes to `[0, 1]`.
2. **Demosaicing (`--demosaic`)**:
   - `opencv_ea` *(default)*: Edge-aware OpenCV Bayer interpolation.
   - `bilinear`: Explicit per-pattern Bayer masks + normalized 3×3 bilinear convolution.
3. **White Balance & Exposure (`--wb`, `--exposure-ev`)**:
   - `gray_world` *(default)*: Scales R and B channels to match average Green luminance.
   - `white_patch`: 99.5th-percentile highlight white balancing.
   - `manual`: Custom `--wb-gains R G B`.
4. **Gamma Correction (`--gamma`)**: Applies display gamma (`1 / 2.2`) to map linear scene-referred RGB into viewable sRGB `uint8`.
5. **Visualizations & Stretch Goal**: Generates a 2×2 `*_stages.png` progression grid (with an 8× Bayer CFA zoom inset) and `*_vs_jpeg.png` side-by-side comparison (`PSNR`, `RMSE`) when a reference JPEG exists.

## Quick Start

### Interactive Web App (Streamlit)
```bash
cd 11_isp_demo
streamlit run app.py
```
Upload your own RAW/Bayer `.pgm`/`.png`/`.npy` or JPEG, or select any bundled sample, and use the stage slider (`0 -> 4`) and sidebar ISP controls to watch each stage live.

### CLI Usage
Run on the real camera RAW + real JPEG inputs (`outputs/real/`):

```bash
cd 11_isp_demo
python main.py real_photos/ --output-dir outputs/real --save-json outputs/real/results.json --debug
```

Generate synthetic 12-bit simulated-Bayer samples and run on them (`outputs/samples/`):

```bash
python generate_samples.py
python main.py samples/ --output-dir outputs/samples --save-json outputs/samples/results.json --debug
```

Run a single file with custom ISP settings:

```bash
python main.py real_photos/real_01_color_checker.pgm --demosaic bilinear --wb white_patch --gamma 2.2 --debug
```

## Bundled Test Data

- **`real_photos/`**:
  - `real_01_color_checker.pgm` — Genuine 10-bit `1920×1080` `RGGB` camera RAW of a Macbeth ColorChecker (from `QiuJueqin/fast-openISP`)
  - `real_02_egyptian_coins.jpg`, `real_03_desk_bill.jpg` — Real camera JPEGs simulated into 12-bit Bayer captures for side-by-side `Mini-ISP vs. Camera JPEG` evaluation
- **`samples/`**: Three deterministic 12-bit `RGGB` simulated-Bayer `uint16` PNGs (`sample_01_macbeth_chart.png`, `sample_02_desert_pyramids.png`, `sample_03_color_stripes.png`) with paired `*_ref.jpg` references.
