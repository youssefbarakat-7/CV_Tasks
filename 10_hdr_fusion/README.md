# Project #10: Multi-Exposure HDR Fusion for Harsh Desert Lighting

Recover highlight and shadow detail from multi-exposure photo brackets using exposure alignment, linearization, hat-weighted radiance merging with motion ghost removal, and tone mapping (`Reinhard`, `ACES`, `Drago`).

## Pipeline Overview

1. **Bracket Loading & Alignment**: Loads 3–5+ exposures sorted by shutter duration (`exposures.json`, `list.txt`, numeric filenames, or EXIF) and aligns handheld shifts via Median Threshold Bitmap (`cv2.createAlignMTB`).
2. **Linearization**: Undoes display sRGB gamma (`z ** gamma`) to recover linear scene-referred intensities.
3. **Weighted Radiance Merge + Ghost Removal (Stretch Goal)**:
   - Weights well-exposed midtones via a Gaussian hat centered at `0.5`, dropping clipped shadows/highlights (`< 0.015` / `> 0.985`) while keeping safe endpoint fallback weights.
   - Detects moving objects across exposures by predicting each frame from the middle reference exposure and suppressing inconsistent pixels.
4. **Tone Mapping (`--tonemap`)**:
   - `reinhard` *(default)*: Global luminance compression + subtle local detail boost (`--key`, `--saturation`).
   - `aces`: Filmic ACES S-curve for high-contrast sunlight.
   - `drago`: OpenCV adaptive logarithmic Drago tone mapper.

## Quick Start

Run on the two bundled real camera HDR brackets (`outputs/real/`):

```bash
cd 10_hdr_fusion
python main.py real_photos/ --output-dir outputs/real --save-json outputs/real/results.json --debug
```

Generate synthetic harsh-desert HDR brackets (including moving-subject ghost test) and run (`outputs/samples/`):

```bash
python generate_samples.py
python main.py samples/ --output-dir outputs/samples --save-json outputs/samples/results.json --debug --compare-deghost
```

Run a single bracket with ACES or Drago tone mapping:

```bash
python main.py real_photos/real_01_memorial --tonemap aces --debug
python main.py real_photos/real_02_sunlit_room --tonemap drago --debug
```

## Tips for Capturing Phone Exposure Brackets

- Use a tripod or brace your phone against a wall and lock focus/exposure manually (`Pro` mode): capture 3–5 shots at `-2 EV`, `-1 EV`, `0 EV`, `+1 EV`, `+2 EV`.
- Place the photos in a folder with an `exposures.json` (or name them by shutter seconds like `img_0.033.jpg`, `img_0.25.jpg`, `img_2.5.jpg`).
- Enable `--compare-deghost` when pedestrians, cars, or palm leaves move between frames.
