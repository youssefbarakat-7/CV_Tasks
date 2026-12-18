# Project #04: Egyptian Currency Coin Counter & Sorter

Count and classify scattered Egyptian coins (`1 EGP`, `50 PT`, `25 PT`) from a single overhead photo using classical OpenCV geometry and HSV color/texture disambiguation.

## Pipeline Overview

1. **Scale Calibration (`--ref-mode`)**:
   - `rect` *(default)*: Detects a known rectangular reference object in-frame (e.g., a 50 mm printed square or an 85.6 × 53.98 mm ID/bank card) to compute `pixels_per_mm` and masks it out before circle detection.
   - `coin`: Calibrates using the largest detected coin (`25.0 mm` for `1 EGP` by default).
   - `manual`: Uses an explicit `--pixels-per-mm` value.
2. **Preprocessing & Circle Detection**: Grayscale conversion + `GaussianBlur` + `HoughCircles` with physical radius bounds derived from the calibrated scale (plus overlap deduplication).
3. **Radius + HSV Color Classification**:
   - Converts each circle's pixel radius to diameter in millimeters.
   - Samples inner core (`<= 0.48r`) vs. outer ring (`0.62r–0.86r`) HSV saturation to classify surface appearance (`bimetallic`, `gold`, `silver`), resolving boundary cases where coin diameters are close.
4. **Annotated Output & Summary**: Draws labeled circles, scale reference box, and a summary HUD panel onto `*_result.png` (and an optional 2×2 `*_pipeline.png` with `--debug`).

## Egyptian Coin Reference Table

| Denomination | Value (EGP) | Diameter (mm) | Appearance |
| :--- | :---: | :---: | :--- |
| **1 EGP** | 1.00 | 25.0 | Bi-metallic (gold/brass inner core, silver outer ring) |
| **50 PT** | 0.50 | 23.0 | Uniform brass / gold |
| **25 PT** | 0.25 | 21.0 | Uniform silver |

## Quick Start

Generate synthetic test images and ground truth:

```bash
cd 04_egyptian_coin_counter
python generate_samples.py
```

Run on a single image with a 50 mm reference square and debug pipeline view:

```bash
python main.py samples/sample_01_mixed_standard.png --ref-width-mm 50 --debug
```

Run with an 85.6 mm standard ID/bank card as the reference:

```bash
python main.py samples/sample_02_card_scale.png --ref-width-mm 85.6 --debug
```

Run on real coin photos in `real_photos/` (using the largest coin as scale reference):

```bash
python main.py real_photos/ --ref-mode coin --output-dir outputs/real --save-json outputs/real/results.json --debug
python main.py samples/sample_01_mixed_standard.png --ref-mode coin
python main.py samples/sample_01_mixed_standard.png --ref-mode manual --pixels-per-mm 10.0
python main.py samples/sample_03_color_tiebreak.png --ref-width-mm 50 --no-color-check
```

Batch-process a folder and save JSON results:

```bash
python main.py samples/ --ref-width-mm 50 --save-json outputs/summary.json
```

## Tips for Photographing Real Coins

- Place coins on a plain, matte, non-reflective sheet of paper (white or dark gray) with good even lighting and minimal shadows.
- Shoot directly overhead (camera parallel to the table) to avoid perspective distortion.
- Include a dark rectangular card (standard bank/ID card = `85.6 mm` wide) or a printed 50 mm square flat next to the coins without touching them.
- If real-photo lighting causes missed or extra circles, tune `--param1` (Canny upper threshold, default `100`) and `--param2` (Hough accumulator threshold, default `32`).
