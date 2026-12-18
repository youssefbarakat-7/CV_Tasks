# Project #05: Automated Bubble-Sheet Exam Grader

Grade multiple-choice bubble sheets from angled or shadowed phone photos using 4-corner homography rectification, illumination-normalized adaptive thresholding, contour-based bubble extraction, filled-bubble ratio scoring, manual-review flagging for ambiguous/double marks, and class-wide item analysis.

## Pipeline Overview

1. **Homography Rectification (`--rectify`)**:
   - `markers` *(default)*: Detects 4 solid black corner fiducial squares on the printable quiz template and warps the sheet to a canonical `900 × 1200 px` frame.
   - `page`: Detects the largest convex 4-corner page outline (for standard bubble sheets without fiducial squares).
2. **Shadow Normalization & Adaptive Threshold**: Divides by a large-kernel background estimate and applies inverted Gaussian adaptive thresholding so printed bubble rings and pencil marks are clean white on black.
3. **Contour Bubble Detection & Row Grouping**: Filters circular bubble contours, deduplicates concentric rings, splits into 1 or 2 columns, and clusters rows left-to-right into choice indices.
4. **Grading & Manual-Review Flagging (Stretch Goal)**:
   - Measures pixel fill ratio inside the inner `0.72r` core of each bubble.
   - Flags `MULTIPLE` (2+ bubbles filled) or `AMBIGUOUS` (erased/partial mark between `0.20` and `0.42`) questions and marks the sheet for manual review instead of silently mis-grading.
5. **Class Item Analysis & Outputs**: Saves `*_graded.png`, optional `*_pipeline.png` (`--debug`), `gradebook.csv`, `results.json`, and `item_analysis.png` (facility % per question).

## Quick Start

Run on the two bundled real photographed bubble sheets (`outputs/real/`):

```bash
cd 05_bubble_sheet_grader
python main.py real_photos/ --rectify page --fill-thresh 0.26 --ambiguous-low 0.23 --output-dir outputs/real --save-json outputs/real/results.json --save-csv outputs/real/gradebook.csv --debug
```

Generate the printable 20-question template (`samples/template_sheet.pdf`) + 12 varied student sheets and grade the full class (`outputs/samples/`):

```bash
python generate_samples.py
python main.py samples/ --rectify markers --output-dir outputs/samples --save-json outputs/samples/results.json --save-csv outputs/samples/gradebook.csv --debug
```

## Printable Template (`samples/template_sheet.pdf`)

Print `samples/template_sheet.pdf` for real quizzes/exams, have students fill bubbles with dark pen or pencil, snap photos from overhead or slight angles on a dark desk, and run with `--rectify markers`.
