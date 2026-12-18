# 02 — Ring-Road Lane & Vehicle-Edge Detector

Classical, regulator-auditable dashcam lane-marking and vehicle-edge detection pipeline built with OpenCV and NumPy (no CNNs or black-box models), including real-time lane-departure warning and automated Day vs. Night robustness telemetry.

## Explainable Pipeline

1. **Auto Day/Night Classification & Photometric Prep** — Measures scene luminance (`L < 72` -> `night`); night frames receive LAB L-channel CLAHE (`clipLimit=2.5`) before feature extraction.
2. **Color-Boosted Grayscale + Canny + Trapezoidal ROI** — Combines HLS white and HSV yellow lane-paint masks with grayscale, smooths with `5x5` Gaussian blur, runs Canny edge detection (`50/150` day, `35/110` night), and masks to the roadway trapezoid.
3. **HoughLinesP + Slope Separation + Weighted Robust Fit** — Filters segments by perspective slope, splits left vs. right lanes, rejects slope outliers against the weighted median & temporal prior, and fits `x = a*y + b` weighted by `length^1.35 * paint_weight`.
4. **Temporal EMA Smoothing & Hold-Over** — Exponential moving average (`alpha = 0.35`) across video frames with up to `6` frames of hold-over across dashed-lane gaps and a post-smoothing non-crossing corridor guard.
5. **Classical Vehicle-Edge Detector** — Extracts balanced horizontal/vertical Sobel edge clusters (plus night red tail-light cues) inside the roadway trapezoid while masking out extrapolated lane ribbons so lane paint never triggers false boxes.
6. **Lane-Departure Warning (Stretch Goal)** — Projects lateral center offset into physical meters (`3.7 m` Ring-Road lane width) and flags `LEFT_DEPARTURE` / `RIGHT_DEPARTURE` beyond `+/- 0.45 m`.

## Quick Start

```bash
# 1. Generate synthetic Cairo Ring-Road Day & Night ground-truth clips
python generate_samples.py

# 2. Run on synthetic samples (outputs/samples/)
python main.py samples --output-dir outputs/samples --debug --save-json

# 3. Run on real dashcam clips & frame (outputs/real/)
python main.py real_photos --output-dir outputs/real --debug --save-json
```

## Verified Results

### Synthetic Cairo Ring-Road Ground-Truth Benchmark (`samples/`)
| Clip | Mode | Both-Lanes Rate | Mean Offset Error | Departure Accuracy | Vehicle Hit Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sample_01_ringroad_day.mp4` (90f) | Day | `100.0%` | `0.094 m` | `91.1%` | `90/90 (100.0%)` |
| `sample_02_ringroad_night.mp4` (90f) | Night | `100.0%` | `0.063 m` | `92.2%` | `90/90 (100.0%)` |

### Real Dashcam Footage Day vs. Night Report (`real_photos/`)
| Clip / Frame | Mode | Frames | Both-Lanes Rate | Temporal Jitter | Avg Luma |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `real_01_solidWhiteRight.mp4` | Day | 221 | `100.0%` | `1.1 px` | `129.0` |
| `real_02_solidYellowLeft.mp4` | Day | 681 | `100.0%` | `1.1 px` | `130.6` |
| `real_04_whiteCarLaneSwitch.jpg` | Day | 1 | `100.0%` | `0.0 px` | `137.1` |
| `real_03_night_drive.mp4` (unlit dark road, `1080p`) | Night | 619 | `32.5%` | `48.1 px` | `9.7` |

## Directory Structure

- `lane_detector.py` — Core `LaneVehicleDetector`, diagnostic 2x2 grid renderer, and Day/Night report generator.
- `main.py` — CLI entrypoint supporting MP4/AVI videos, images, or batch folders.
- `generate_samples.py` — Deterministic Cairo Ring-Road Day & Night video + ground-truth generator.
- `real_photos/` — Open-licensed real dashcam clips & frame + `sources.json`.
- `samples/` — Generated `sample_01_ringroad_day.mp4`, `sample_02_ringroad_night.mp4`, and `ground_truth.json`.
- `outputs/real/` & `outputs/samples/` — Annotated `.mp4` videos, `*_keyframe.png`, `*_pipeline.png`, `robustness_report.png`, and `results.json`.
