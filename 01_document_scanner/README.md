# Project #01: Automatic Document & ID Scanner

Turn angled phone photos of textbook pages, notes, or ID cards into flat, shadow-cleaned scans (and multi-page PDFs) using classical OpenCV geometry and adaptive illumination normalization.

## Pipeline Overview

1. **Corner Detection (`--method`)**:
   - `auto` *(default)*: Tries morphological contour + `approxPolyDP` 4-corner extraction first, falls back to **Hough-line intersection** (stretch goal), and falls back to `minAreaRect` if needed.
   - `contour`: Suppresses interior text via grayscale morphological closing, extracts Canny/Otsu page contours, and validates convex 4-corner quads.
   - `hough`: Groups `cv2.HoughLines` into two perpendicular orientation families, picks the two spatial boundary lines in each family, and solves the 4 pairwise intersections.
2. **Perspective Rectification (`--aspect-ratio`)**: Orders corners `[TL, TR, BR, BL]`, computes natural or target (`a4` / `id`) dimensions, applies `getPerspectiveTransform` + `warpPerspective`, and trims thin edge fringes.
3. **Scan Enhancement (`--mode`)**:
   - `bw` *(default)*: Large-kernel illumination normalization (removes cast shadows) + `adaptiveThreshold` for a crisp scanned look.
   - `gray`: Shadow-normalized grayscale with percentile contrast stretch.
   - `color`: LAB-space illumination normalization + gentle CLAHE on luminance (ideal for ID cards).
4. **Output & PDF Export**: Saves `*_scan.png`, optional 2×2 `*_pipeline.png` (`--debug`), JSON metadata (`--save-json`), and multi-page PDFs (`--pdf`).

## Quick Start

Generate synthetic perspective-distorted test pages and ground truth:

```bash
cd 01_document_scanner
python generate_samples.py
```

Scan a textbook page (B&W + debug pipeline view):

```bash
python main.py samples/sample_01_textbook_page.png --mode bw --debug
```

Scan an ID card (color + ID aspect ratio):

```bash
python main.py samples/sample_02_id_card.png --mode color --aspect-ratio id --debug
```

Test shadow removal or explicit Hough-line corner detection:

```bash
python main.py samples/sample_03_shadow_document.png --mode bw --debug
python main.py samples/sample_01_textbook_page.png --method hough --debug
```

Batch-scan a folder into one multi-page PDF:

```bash
python main.py samples/ --mode bw --pdf outputs/all_scans.pdf --save-json outputs/summary.json
```

## Real Test Photos (`real_photos/` — 30 Images)

Thirty real-world phone document and receipt photos are included in `real_photos/` (indexed in `real_photos/sources.json`):
- **7 photos** (`real_01`–`real_07`) from `andrewdcampbell/OpenCV-Document-Scanner` (MIT license)
- **23 photos** (`real_08`–`real_30`) from `naver-clova-ix/cord-v2` (CC-BY-4.0 license)

Run the full 30-image evaluation batch + 30-page PDF export:

```bash
python main.py real_photos/ --mode bw --output-dir outputs/real --pdf outputs/real/scans.pdf --save-json outputs/real/results.json --debug
```

## Tips for Real Phone Photos

- Place the page or ID card flat on a contrasting surface (e.g., white paper on a dark table, or a dark ID card on a clean lighter/darker mat) with all 4 corners visible inside the frame.
- Drop your own phone photos in `real_photos/` and re-run the command above.
- For colored ID cards or diagrams, use `--mode color` (or `--mode gray` for pencil sketches); for black-and-white printed/handwritten notes, `--mode bw` gives the sharpest result.
