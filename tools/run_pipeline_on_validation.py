"""
run_pipeline_on_validation.py - run the OCR pipeline on the validation set (validation/images/*.jpg, already
CROPPED to one table per image) to produce predictions for teds_eval.py.

    py -3.10 tools/run_pipeline_on_validation.py --val-images validation\\validation\\images --out validation_predictions
    py -3.10 tools/run_pipeline_on_validation.py --val-images validation\\validation\\images --out pred_surya --ocr surya ^
        --surya-ocr-dir validation_predictions\\_ocr      # Surya-only, reusing the Surya OCR of an earlier run

Result: validation_predictions/<image>.json (same names as the ground truth in validation/labels/).

Notes:
- the images are already table crops -> step 4 (YOLO) is skipped; steps 1, 2, 3 (OCR) and step 5 (structure)
  run directly on them (they are the "crops_dir" step5.run() expects).
- --ocr hybrid (default): steps 1, 2, 3 as in the pipeline. --ocr surya: only step 1, the Surya lines go straight to
  step 6 (Surya-only configuration of Table 3.8).
- --surya-ocr-dir: reuse the step 1 output of an earlier run (Surya takes ~2.5 h on the 1,000 images).
- step 6 does NOT call step6_match.run() (it pairs "..._table_00" files with YOLO detections, which do not exist
  here); it calls _build_cells() + _match() directly with offset (0, 0).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # project root
sys.path.insert(0, str(ROOT))

from steps import step1_surya_ocr, step2_paddle_numbers, step3_merger
from steps import step5_table_structure
from steps import step6_match
from config.settings import (
    PADDLE_LANG,
    TABLE_STRUCT_MODEL_PATH,
    TABLE_STRUCT_DEVICE,
    TABLE_STRUCT_SCORE_THRESH,
)
from utils.common import load_json, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-images", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ocr", choices=["hybrid", "surya"], default="hybrid",
                    help="hybrid = Surya + PP-OCRv5 numbers (steps 1-3, default); surya = Surya only (step 1)")
    ap.add_argument("--surya-ocr-dir", type=Path, default=None,
                    help="existing step 1 output (<image>.json) to reuse instead of running Surya again")
    ap.add_argument("--score-thresh", type=float, default=TABLE_STRUCT_SCORE_THRESH,
                    help="TATR confidence threshold used at inference (default: TABLE_STRUCT_SCORE_THRESH "
                         "in config/settings.py, the value main.py uses). The reported runs used 0.3.")
    args = ap.parse_args()

    ocr_dir = args.surya_ocr_dir or (args.out / "_ocr")
    paddle_dir = args.out / "_paddle"
    merged_dir = args.out / "_merged"
    # one structure folder per threshold: step 5 skips files that already exist, so a shared folder would
    # silently reuse the structure of another threshold
    struct_dir = args.out / f"_structure_t{args.score_thresh:g}"
    final_dir = args.out
    for d in (args.out / "_ocr", paddle_dir, merged_dir, struct_dir, final_dir):
        d.mkdir(parents=True, exist_ok=True)

    images = sorted(list(args.val_images.glob("*.jpg")) + list(args.val_images.glob("*.png")))
    print(f"Validation images: {len(images)}")

    if args.surya_ocr_dir:
        print(f"Step 1: reusing Surya OCR from {ocr_dir}")
    else:
        print("Step 1: Surya OCR ...")
        step1_surya_ocr.run(input_dir=args.val_images, output_dir=ocr_dir)

    if args.ocr == "hybrid":
        print("Step 2: Paddle numbers ...")
        step2_paddle_numbers.run(input_dir=args.val_images, output_dir=paddle_dir, lang=PADDLE_LANG)

        print("Step 3: Merger ...")
        step3_merger.run(surya_dir=ocr_dir, paddle_dir=paddle_dir, output_dir=merged_dir)
        text_dir = merged_dir
    else:
        print("Steps 2-3 skipped (--ocr surya): Surya lines go straight to step 6")
        text_dir = ocr_dir

    print(f"Step 5: Table structure (TATR threshold {args.score_thresh:g}) ...")
    step5_table_structure.run(
        crops_dir=args.val_images,
        output_dir=struct_dir,
        model_path=TABLE_STRUCT_MODEL_PATH,
        device=TABLE_STRUCT_DEVICE,
        score_thresh=args.score_thresh,
    )

    print("Step 6: Match (_build_cells + _match directly, offset=0) ...")
    n_ok = n_skip = 0
    for img_path in images:
        stem = img_path.stem
        struct_path = struct_dir / f"{stem}.json"
        merged_path = text_dir / f"{stem}.json"
        out_path = final_dir / f"{stem}.json"

        if not struct_path.exists() or not merged_path.exists():
            print(f"  SKIP {stem} (structure or merged OCR missing)")
            n_skip += 1
            continue

        try:
            structure_data = load_json(struct_path)
            # strip Surya's HTML tags here too, so OCR reused from runs made before step 1 removed them is
            # scored the same way as fresh output
            ocr_items = [dict(it, text=step1_surya_ocr._strip_html(it.get("text", "")))
                         for it in load_json(merged_path).get("ocr", [])]

            if not structure_data:
                # step 5 writes [] for an invalid structure (see _validate_structure)
                save_json({"cells": []}, out_path)
                n_skip += 1
                continue

            cells = step6_match._build_cells(structure_data)
            cells, _outside = step6_match._match(cells, ocr_items, offset_x=0, offset_y=0)

            for c in cells:
                c.pop("_texts", None)        # internal field (should already be gone)
            save_json({"cells": cells}, out_path)
            n_ok += 1
        except Exception as e:
            print(f"  ERROR {stem}: {e}")
            n_skip += 1

    print(f"\nDone. {n_ok} images OK, {n_skip} skipped/failed.")
    print(f"Predictions saved in: {final_dir}")


if __name__ == "__main__":
    main()
