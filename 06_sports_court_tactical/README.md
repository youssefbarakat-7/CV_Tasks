# Project #06: Sports Court Line Detector & Top-Down Tactical View

Detect sports court line markings (`futsal`, `basketball`, `tennis`) from broadcast-angle or stands-view photos, match outer boundaries to a known court template, warp into a top-down tactical diagram via homography, and project marked player/ball coordinates into real-world court meters.

## Pipeline Overview

1. **White-Line Segmentation**: Grayscale morphological Top-Hat (`15×15`) + low-saturation bright HSV mask + Canny edges, lightly closed to bridge players/feet crossing lines.
2. **Hough Line Detection & Boundary Matching**: Runs `HoughLinesP`, clusters collinear segments into near-horizontal baselines/endlines and converging sidelines, and intersects the outermost court boundaries to recover `[TL, TR, BR, BL]`.
3. **Homography & Top-Down Tactical Diagram**: Computes `H` from detected corners to the selected parametric court template (`futsal` `40×20 m`, `basketball` `28×15 m`, `tennis` `10.97×23.77 m`) and renders both the warped camera top-down view and clean tactical diagram.
4. **Player & Ball Projection (Stretch Goal)**: Projects pixel positions from `--points`, `.meta.json`, or interactive `--click-points` into tactical diagram pixels and real-world `(x_m, y_m)` court meters.

## Quick Start

Run on the two real 2K broadcast court photos (`outputs/real/`):

```bash
cd 06_sports_court_tactical
python main.py real_photos/ --output-dir outputs/real --save-json outputs/real/results.json --debug
```

Generate synthetic futsal & basketball stands-view scenes and run (`outputs/samples/`):

```bash
python generate_samples.py
python main.py samples/ --output-dir outputs/samples --save-json outputs/samples/results.json --debug
```

Click players or the ball interactively on any campus court photo:

```bash
python main.py your_court_photo.jpg --court futsal --click-points --debug
```
