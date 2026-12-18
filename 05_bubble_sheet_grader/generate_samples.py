"""Generate printable 20-question bubble-sheet template + 12 varied photographed student sheets."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CHOICES = ["A", "B", "C", "D"]
ANSWER_KEY = {
    1: "B", 2: "D", 3: "A", 4: "C", 5: "B",
    6: "A", 7: "D", 8: "C", 9: "B", 10: "A",
    11: "C", 12: "B", 13: "D", 14: "A", 15: "C",
    16: "D", 17: "B", 18: "A", 19: "C", 20: "D",
}


def _bubble_center(q_num: int, choice_idx: int) -> tuple[int, int]:
    """Return canonical (x, y) center on the 900x1200 template."""
    col = 0 if q_num <= 10 else 1
    row = (q_num - 1) % 10
    base_x = 175 if col == 0 else 575
    cx = base_x + choice_idx * 65
    cy = 205 + row * 92
    return cx, cy


def render_blank_template(w: int = 900, h: int = 1200) -> np.ndarray:
    """Render clean 20-question quiz sheet with 4 solid black corner fiducial squares."""
    sheet = np.full((h, w, 3), (248, 248, 246), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 4 corner fiducial squares centered at (60,60), (840,60), (840,1140), (60,1140)
    for mx, my in ((60, 60), (840, 60), (840, 1140), (60, 1140)):
        cv2.rectangle(sheet, (mx - 22, my - 22), (mx + 22, my + 22), (18, 18, 18), -1)

    # Header (strictly inside y <= 135)
    cv2.putText(sheet, "MSA UNIVERSITY - CSE381 QUIZ", (140, 68), font, 0.95, (25, 32, 48), 2, cv2.LINE_AA)
    cv2.putText(sheet, "NAME: ______________________   ID: ____________", (140, 110), font, 0.56, (50, 56, 70), 1, cv2.LINE_AA)
    cv2.line(sheet, (105, 134), (795, 134), (70, 80, 100), 2)

    # Column choice headers
    for col_base in (175, 575):
        for idx, letter in enumerate(CHOICES):
            cv2.putText(sheet, letter, (col_base + idx * 65 - 7, 165), font, 0.58, (60, 68, 85), 2, cv2.LINE_AA)

    # 20 questions x 4 circular bubbles
    for q_num in range(1, 21):
        col = 0 if q_num <= 10 else 1
        lx = 96 if col == 0 else 494
        _, cy = _bubble_center(q_num, 0)
        cv2.putText(sheet, f"{q_num:>2}.", (lx, cy + 7), font, 0.62, (35, 40, 52), 2, cv2.LINE_AA)
        for idx in range(4):
            cx, cy = _bubble_center(q_num, idx)
            cv2.circle(sheet, (cx, cy), 21, (40, 44, 54), 2, cv2.LINE_AA)

    cv2.putText(
        sheet,
        "Fill ONE bubble completely per question. Erase mistakes cleanly.",
        (145, 1152),
        font,
        0.52,
        (75, 80, 92),
        1,
        cv2.LINE_AA,
    )
    return sheet


def _draw_pencil_mark(
    sheet: np.ndarray,
    cx: int,
    cy: int,
    r: int,
    mode: str,
    rng: np.random.Generator,
) -> None:
    """Draw realistic pencil/pen fill ('full') or partial erasure smudge ('ambiguous')."""
    if mode == "full":
        # Solid slightly irregular dark shading covering ~85% of inner bubble
        fill_r = int(round(r * rng.uniform(0.84, 0.96)))
        off_x = int(rng.integers(-2, 3))
        off_y = int(rng.integers(-2, 3))
        dark = int(rng.integers(24, 52))
        cv2.circle(sheet, (cx + off_x, cy + off_y), fill_r, (dark, dark, dark + 4), -1, cv2.LINE_AA)
        # Extra pencil strokes for texture
        for _ in range(4):
            dx1, dy1 = int(rng.integers(-8, 9)), int(rng.integers(-8, 9))
            dx2, dy2 = int(rng.integers(-8, 9)), int(rng.integers(-8, 9))
            cv2.line(sheet, (cx + dx1, cy + dy1), (cx + dx2, cy + dy2), (18, 18, 22), 3, cv2.LINE_AA)
    elif mode == "ambiguous":
        # Partial erased smudge covering ~26-34% of inner core (stays cleanly in [0.20, 0.40])
        cv2.ellipse(sheet, (cx - 2, cy + 1), (10, 6), int(rng.integers(-35, 35)), 0, 360, (78, 78, 82), -1, cv2.LINE_AA)
        cv2.line(sheet, (cx - 9, cy - 4), (cx + 8, cy + 5), (64, 64, 68), 3, cv2.LINE_AA)


def _simulate_phone_photo(
    sheet: np.ndarray,
    idx: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Project filled sheet onto a dark textured desk with perspective tilt and shadow."""
    bw, bh = 1200, 1450
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    base = np.array([46.0, 56.0, 72.0], dtype=np.float32) + rng.uniform(-10, 10, size=3)
    streak = np.sin(yy * 0.06 + np.sin(xx * 0.015) * 2.5) * 5.0
    bg = np.zeros((bh, bw, 3), dtype=np.float32)
    for c in range(3):
        bg[:, :, c] = base[c] + streak
    bg += rng.normal(0.0, 2.5, size=(bh, bw, 1))
    bg = np.clip(bg, 0, 255).astype(np.uint8)

    sh, sw = sheet.shape[:2]
    src = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], dtype=np.float32)

    # Distinct realistic phone camera tilts per student
    j = rng.uniform(-38, 38, size=(4, 2)).astype(np.float32)
    dst = np.array(
        [[145, 115], [1055, 125], [1075, 1335], [130, 1325]], dtype=np.float32
    ) + j

    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(sheet, H, (bw, bh), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), H, (bw, bh), flags=cv2.INTER_LINEAR)

    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    photo = warped.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)

    # Optional uneven cast shadow on half the students
    if idx % 2 == 0:
        ang = rng.uniform(0.3, 0.9)
        diag = ang * (xx / bw) + (1.0 - ang) * (yy / bh) - 0.55
        shadow = 1.0 - 0.30 * (1.0 / (1.0 + np.exp(-diag * 12.0)))
        photo *= shadow[:, :, None]

    noise = rng.normal(0.0, 2.0, size=(bh, bw, 1)).astype(np.float32)
    return np.clip(photo + noise, 0, 255).astype(np.uint8)


def build_samples(samples_dir: Path) -> dict:
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    blank = render_blank_template()
    cv2.imwrite(str(samples_dir / "template_sheet.png"), blank)
    Image.fromarray(cv2.cvtColor(blank, cv2.COLOR_BGR2RGB)).save(
        str(samples_dir / "template_sheet.pdf"), "PDF", resolution=150.0
    )

    key_payload = {
        "num_choices": 4,
        "choices": CHOICES,
        "columns": 2,
        "answers": {str(k): v for k, v in ANSWER_KEY.items()},
    }
    (samples_dir / "answer_key.json").write_text(json.dumps(key_payload, indent=2), encoding="utf-8")

    # Define 12 realistic students: 9 clean sheets + 3 manual-review edge-case sheets
    ground_truth: dict[str, dict] = {}
    target_accuracies = [1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.55, 0.85, 0.80, 0.75]

    for s_idx, acc in enumerate(target_accuracies, start=1):
        sheet = blank.copy()
        fname = f"student_{s_idx:02d}.png"
        n_correct = int(round(acc * 20))
        q_indices = list(range(1, 21))

        # Make Q7 and Q14 intentionally missed more often for informative item analysis
        weights = np.array([0.4 if q in (7, 14) else 1.0 for q in q_indices], dtype=np.float64)
        weights /= weights.sum()
        correct_set = set(rng.choice(q_indices, size=n_correct, replace=False, p=weights).tolist())

        # Special review-flag cases on students 10, 11, 12
        multi_qs: set[int] = set()
        ambig_qs: set[int] = set()
        blank_qs: set[int] = set()
        if s_idx == 10:
            multi_qs = {4, 15}
        elif s_idx == 11:
            ambig_qs = {8}
        elif s_idx == 12:
            multi_qs = {3}
            ambig_qs = {17}
            blank_qs = {19}
        elif s_idx == 8:
            blank_qs = {12}

        expected_questions = {}
        expected_score = 0

        for q in range(1, 21):
            true_ans = ANSWER_KEY[q]
            true_i = CHOICES.index(true_ans)
            wrong_choices = [i for i in range(4) if i != true_i]

            if q in multi_qs:
                other_i = int(rng.choice(wrong_choices))
                for ci in (true_i, other_i):
                    cx, cy = _bubble_center(q, ci)
                    _draw_pencil_mark(sheet, cx, cy, 21, "full", rng)
                expected_questions[str(q)] = "MULTIPLE"
            elif q in ambig_qs:
                # One faintly erased wrong mark + one full mark on s_idx==11, or sole faint mark on s_idx==12
                cx_a, cy_a = _bubble_center(q, int(wrong_choices[0]))
                _draw_pencil_mark(sheet, cx_a, cy_a, 21, "ambiguous", rng)
                if s_idx == 11:
                    cx_f, cy_f = _bubble_center(q, true_i)
                    _draw_pencil_mark(sheet, cx_f, cy_f, 21, "full", rng)
                expected_questions[str(q)] = "AMBIGUOUS"
            elif q in blank_qs:
                expected_questions[str(q)] = "BLANK"
            elif q in correct_set:
                cx, cy = _bubble_center(q, true_i)
                _draw_pencil_mark(sheet, cx, cy, 21, "full", rng)
                expected_questions[str(q)] = "CORRECT"
                expected_score += 1
            else:
                wi = int(rng.choice(wrong_choices))
                cx, cy = _bubble_center(q, wi)
                _draw_pencil_mark(sheet, cx, cy, 21, "full", rng)
                expected_questions[str(q)] = "WRONG"

        photo = _simulate_phone_photo(sheet, s_idx, rng)
        cv2.imwrite(str(samples_dir / fname), photo)

        flagged_qs = sorted(multi_qs | ambig_qs)
        ground_truth[fname] = {
            "score": expected_score,
            "needs_manual_review": bool(flagged_qs),
            "flagged_questions": flagged_qs,
            "statuses": expected_questions,
        }

    (samples_dir / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return ground_truth


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "samples"
    gt = build_samples(root)
    print(f"Generated printable template_sheet.pdf + {len(gt)} student sheets.")
