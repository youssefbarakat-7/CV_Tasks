# 08 — Photogrammetric Fruit & Produce Sizer

Tier 2 agricultural computer-vision pipeline for real-world fruit/produce sizing, perspective-corrected metric plane calibration, and CIELAB ripeness & quality grading from single photos.

## Pipeline

1. **One-Time Camera Calibration (`--calibrate`)** — Detects 9×6 checkerboard corners across calibration frames (`cv2.findChessboardCorners` + `cornerSubPix`), estimates camera matrix `K` and lens distortion `dist` via `cv2.calibrateCamera`, and undistorts input frames.
2. **Planar Reference Calibration & Rectification** — Automatically chooses between:
   - **`checkerboard`:** Detects an in-plane `4×3` (`10 mm`) reference card, solves planar homography `H`, and warps tilted tabletop shots onto a true orthographic metric canvas.
   - **`ruler`:** Locates a horizontal metric ruler strip (`bottom` / `top`), isolates tick marks via black-hat morphology, and estimates the `1 mm` tick period using autocorrelation + parabolic sub-pixel interpolation + octave/harmonic verification.
3. **Background-Invariant Produce Segmentation** — Computes chromaticity-weighted CIELAB background distance, applies Otsu thresholding + thin green-vine suppression + per-ROI GrabCut refinement (guarded against glare holes and dark shadows), and splits touching round produce via smoothed distance-transform `watershed`.
4. **Metric Back-Projection & Ripeness Grading** — Converts rotated minimum bounding box dimensions to physical `length_mm`, `width_mm`, `equiv_diameter_mm`, `area_cm2`, and spheroid `est_volume_cm3`, then grades tomato (`Green` → `Breaker` → `Pink` → `Red` → `Overripe`) and date (`Khalal` → `Rutab` → `Tamr`) ripeness and export grade.

## Quick Start

```bash
# 1. Calibrate camera intrinsics from checkerboard images (OpenCV samples)
python main.py --calibrate calibration --board 9x6 --square-mm 25 --save-calib calibration/camera_calibration.json

# 2. Generate calibrated synthetic test scenes (overhead card, 18-deg tilted + distorted dates, ruler)
python generate_samples.py

# 3. Measure synthetic ground-truth scenes (with lens undistortion)
python main.py samples --calib samples/synthetic_calibration.json --output-dir outputs/samples --debug --save-json

# 4. Measure real Wikimedia tomato-with-ruler photos
python main.py real_photos --output-dir outputs/real --debug --save-json
```

## Verified Results

- **Camera Calibration (`calibration/left01.jpg`–`left06.jpg`, 9×6 @ 25 mm):** `0.5189 px` reprojection RMSE (`fx=538.3, fy=538.5, k1=-0.2683`).
- **Synthetic Benchmark (`outputs/samples/results.json`):**
  - `sample_01_tomatoes_overhead.png` (checkerboard `4.79 px/mm`): `4/4` items, mean error `0.76 mm` (L) / `0.46 mm` (W).
  - `sample_02_dates_angled.png` (18° tilt + radial distortion, checkerboard `4.06 px/mm`): `5/5` items, mean error `0.73 mm` (L) / `0.50 mm` (W), `5/5` exact ripeness match (`Khalal`, `Rutab`, `Tamr`).
  - `sample_03_tomatoes_ruler.png` (auto ruler `5.14 px/mm`): `3/3` items, mean error `0.62 mm` (L) / `1.83 mm` (W), `3/3` exact ripeness match (`Breaker`, `Red`).
- **Real Tomato-with-Ruler Photos (`outputs/real/results.json`):**
  - `real_01_vitendo_tomato_ruler.jpg`: ruler detected at `6.35 px/mm` (`Red (Ripe)` vine cluster).
  - `real_02_dulcita_tomato_ruler.jpg`: ruler detected at `6.99 px/mm` (isolated cherry tomatoes measured at `27.1 × 26.5 mm` and `28.1 × 27.5 mm`, `Red (Ripe) | Grade A`).
  - `real_03_ochsenherz_tomato_ruler.jpg`: ruler detected at `6.87 px/mm`, watershed separated both beefsteak tomatoes at `79.4 × 75.0 mm` and `80.5 × 74.6 mm` (`Red (Ripe) | Grade A`).

## Directory Structure

- `produce_sizer.py` — Camera calibration, homography/ruler scale recovery, Lab-Otsu + GrabCut + watershed segmentation, sizing, grading, and visualizers.
- `main.py` — CLI runner for `--calibrate` and produce batch measurement.
- `generate_samples.py` — Generates calibrated tomatoes/dates ground-truth scenes (`samples/`).
- `calibration/` — Real OpenCV checkerboards + `camera_calibration.json` + `sources.json`.
- `real_photos/` — Wikimedia Commons CC-BY-SA tomato-with-ruler photos + `sources.json`.
- `outputs/samples/` & `outputs/real/` — Annotated results, 2×2 debug grids, `grading_summary.png`, and `results.json`.
