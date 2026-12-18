"""CLI entry point for Project #05: Automated Bubble-Sheet Exam Grader."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

from omr_grader import (
    GraderConfig,
    SheetResult,
    compute_item_analysis,
    grade_sheet,
    load_answer_key,
    render_item_analysis_chart,
    render_pipeline_visual,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Automatically grade photographed bubble-sheet exams with item analysis and review flags."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a bubble-sheet photo or a directory of student sheets.",
    )
    parser.add_argument(
        "--answer-key",
        type=Path,
        default=None,
        help="Path to answer_key.json (default: <input_dir>/answer_key.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "outputs",
        help="Directory for graded outputs (default: ./outputs).",
    )
    parser.add_argument(
        "--rectify",
        choices=["markers", "page"],
        default="markers",
        help="Homography rectification mode (default: markers).",
    )
    parser.add_argument(
        "--fill-thresh",
        type=float,
        default=0.42,
        help="Filled-bubble ratio threshold for a marked choice (default: 0.42).",
    )
    parser.add_argument(
        "--ambiguous-low",
        type=float,
        default=0.20,
        help="Lower ratio threshold for flagging partial/erased ambiguous marks (default: 0.20).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also save 2x2 *_pipeline.png stage visuals.",
    )
    parser.add_argument(
        "--save-json",
        nargs="?",
        const="AUTO",
        default=None,
        help="Save JSON grading & item-analysis report.",
    )
    parser.add_argument(
        "--save-csv",
        nargs="?",
        const="AUTO",
        default=None,
        help="Save CSV class gradebook.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display each graded sheet in an OpenCV window.",
    )
    return parser.parse_args(argv)


def collect_sheets(input_path: Path) -> tuple[list[Path], Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [input_path], input_path.parent

    sheets = sorted(
        p
        for p in input_path.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and p.stem not in ("template_sheet",)
    )
    if not sheets:
        raise ValueError(f"No bubble-sheet images found in: {input_path}")
    return sheets, input_path


def _write_csv(results: list[SheetResult], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sheet", "score", "total", "percentage", "needs_manual_review", "flagged_questions"]
        )
        for r in results:
            writer.writerow(
                [
                    r.sheet_path.name,
                    r.score,
                    r.total_questions,
                    f"{r.percentage:.1f}",
                    r.needs_manual_review,
                    ";".join(f"Q{q}" for q in r.flagged_questions),
                ]
            )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        sheet_paths, input_dir = collect_sheets(args.input)
        key_path = args.answer_key or (input_dir / "answer_key.json")
        if not key_path.exists():
            raise FileNotFoundError(f"Answer key JSON not found: {key_path}")
        key = load_answer_key(key_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = GraderConfig(
        rectify_mode=args.rectify,
        fill_thresh=args.fill_thresh,
        ambiguous_low=args.ambiguous_low,
    )

    results: list[SheetResult] = []
    print("=" * 76)
    print(f"{'Sheet':<22}  {'Score':>8}  {'Pct':>6}  {'Review':<14}  {'Flagged'}")
    print("-" * 76)

    for spath in sheet_paths:
        try:
            res = grade_sheet(spath, key, cfg)
        except Exception as exc:
            print(f"Error grading {spath.name}: {exc}", file=sys.stderr)
            return 1

        results.append(res)
        graded_path = args.output_dir / f"{spath.stem}_graded.png"
        cv2.imwrite(str(graded_path), res.debug_stages["graded"])

        if args.debug:
            pipe_path = args.output_dir / f"{spath.stem}_pipeline.png"
            cv2.imwrite(str(pipe_path), render_pipeline_visual(res))

        rev_str = "MANUAL REVIEW" if res.needs_manual_review else "OK"
        flg_str = ", ".join(f"Q{q}" for q in res.flagged_questions) if res.flagged_questions else "-"
        print(
            f"{spath.name:<22}  {res.score:>3}/{res.total_questions:<4}  "
            f"{res.percentage:5.1f}%  {rev_str:<14}  {flg_str}"
        )

        if args.show:
            cv2.imshow(f"Graded - {spath.name}", res.debug_stages["graded"])
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    item_analysis, summary = compute_item_analysis(results)
    if len(results) >= 2:
        chart_img = render_item_analysis_chart(item_analysis, summary)
        chart_path = args.output_dir / "item_analysis.png"
        cv2.imwrite(str(chart_path), chart_img)
        print("-" * 76)
        print(
            f"Class Summary: mean={summary['mean_pct']:.1f}% | "
            f"min={summary['min_pct']:.1f}% | max={summary['max_pct']:.1f}% | "
            f"manual_review={summary['manual_review_sheets']}/{summary['sheets_graded']}"
        )
        print(f"Item Analysis Chart: {chart_path}")

    if args.save_csv is not None or len(results) >= 2:
        csv_path = (
            args.output_dir / "gradebook.csv"
            if (args.save_csv is None or args.save_csv == "AUTO")
            else Path(args.save_csv)
        )
        _write_csv(results, csv_path)
        print(f"Gradebook CSV      : {csv_path}")

    if args.save_json is not None:
        json_path = (
            args.output_dir / "results.json"
            if args.save_json == "AUTO"
            else Path(args.save_json)
        )
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": summary,
            "item_analysis": item_analysis,
            "sheets": [r.to_dict() for r in results],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Results JSON       : {json_path}")

    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
