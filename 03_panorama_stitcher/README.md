# Project #03: Landmark & Campus Panorama Stitcher

Stitch 3+ overlapping photos of a landmark or campus into one wide, seamlessly blended panorama from scratch using classical OpenCV primitives (`SIFT`/`ORB` -> ratio test -> RANSAC homography -> automatic pairwise-order MST -> center-anchored inverse warping -> multi-band/feather blending).

## Pipeline Overview

1. **Feature Extraction & Ratio Test (`--feature`)**: Detects `SIFT` or `ORB` keypoints/descriptors and filters correspondences with Lowe's ratio test (`--ratio 0.75`).
2. **RANSAC Homography**: Estimates pairwise planar homographies with geometric sanity checks (`det(H[:2, :2])` and minimum inliers).
3. **Automatic Pairwise-Order Detection (Stretch Goal)**: Evaluates all pairs `(i, j)`, builds a Maximum Spanning Tree (MST) by inlier count, extracts the sequence along the longest path, and orients left-to-right automatically.
4. **Center-Anchored Inverse Warping**: Anchors the middle frame (`I_3`) and propagates homographies outward to minimize projective distortion at the wings.
5. **Blending (`--blend`)**:
   - `multiband` *(default)*: 5-level Laplacian pyramid blending over Voronoi distance-transform seams (smoothly hides exposure shifts between shots without blurring fine edges).
   - `feather`: Distance-transform weighted linear alpha blending.

## Quick Start

Run on the two bundled real landmark/campus photo sets (`outputs/real/`):

```bash
cd 03_panorama_stitcher
python main.py real_photos/ --output-dir outputs/real --save-json outputs/real/results.json --debug
```

Generate synthetic 4-shot Giza skyline + scrambled-order test sets and run (`outputs/samples/`):

```bash
python generate_samples.py
python main.py samples/ --output-dir outputs/samples --save-json outputs/samples/results.json --debug
```

Try `ORB` + `feather` on a single panorama folder:

```bash
python main.py real_photos/real_01_budapest --feature orb --blend feather --debug
```

## Tips for Shooting Your Own Campus Panorama

- Stand in one spot and pivot the camera around the lens (avoid walking sideways between shots to prevent parallax).
- Aim for **35%–50% overlap** between consecutive shots and lock exposure/focus if your phone allows it.
- Drop 3–6 photos (even in arbitrary/scrambled filenames) into a folder under `real_photos/` and run `python main.py real_photos/your_set --debug`.
