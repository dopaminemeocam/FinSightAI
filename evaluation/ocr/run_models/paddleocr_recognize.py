"""
paddleocr_recognize.py - run PaddleOCR PP-OCRv5, default models on a folder of images and write one JSON per image:
{"ocr": [{"text": ..., "bbox": [x1, y1, x2, y2]}, ...]} (the input of evaluation/ocr/evaluate_*.py).

    python evaluation/ocr/run_models/paddleocr_recognize.py --input <images> --output <json_folder>

The recognition code is the original script used for the report; only the command-line arguments were added.
"""
# ============================================================
#   SUA DUONG DAN O DAY
# ============================================================

INPUT_DIR   = ""   # or pass --input
OUTPUT_DIR  = ""   # or pass --output

# Nhan dien MOT anh cu the (de trong "" = xu ly toan bo folder)
SINGLE_FILE = ""

# ============================================================
#   KHONG CAN SUA BEN DUOI
# ============================================================

import os
import sys
import time
import json
from pathlib import Path

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def load_model():
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(
        ocr_version="PP-OCRv5",
        lang="vi",
        use_textline_orientation=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
    )
    return ocr


def process_image(ocr, image_path: Path) -> dict:
    results = list(ocr.predict(str(image_path)))
    r = results[0]

    texts  = r["rec_texts"]   # list string
    scores = r["rec_scores"]  # list float
    boxes  = r["rec_boxes"]   # list [x1,y1,x2,y2]

    ocr_list = []
    for text, score, box in zip(texts, scores, boxes):
        text = text.strip()
        if not text:
            continue
        bbox = [int(v) for v in box]  # [x1, y1, x2, y2]
        ocr_list.append({
            "text": text,
            "bbox": bbox,
            "score": round(float(score), 4)
        })

    ocr_list.sort(key=lambda r: (r["bbox"][1] // 20, r["bbox"][0]))
    return {"ocr": ocr_list}


def collect_images(input_dir: Path, single_file: str):
    if single_file:
        target = input_dir / single_file
        if not target.exists():
            print(f"Khong tim thay file: {target}")
            sys.exit(1)
        return [target]
    images = sorted([
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
    ])
    if not images:
        print(f"Khong tim thay anh nao trong: {input_dir}")
        sys.exit(0)
    return images



def _parse_args():
    """Command-line arguments; the values above are only defaults."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=INPUT_DIR or None, required=not INPUT_DIR, help="folder of images")
    ap.add_argument("--output", default=OUTPUT_DIR or None, required=not OUTPUT_DIR, help="folder for the JSON files")
    ap.add_argument("--single", default=SINGLE_FILE, help="process only this file name (default: whole folder)")
    return ap.parse_args()


def main():
    args = _parse_args()
    input_dir  = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"Folder dau vao khong ton tai: {input_dir}")
        sys.exit(1)

    images = collect_images(input_dir, args.single)
    mode = f"file don: {args.single}" if args.single else f"toan bo folder ({len(images)} anh)"

    print("=" * 60)
    print("  PaddleOCR PP-OCRv5 -> JSON (text + bbox)")
    print("=" * 60)
    print(f"Input   : {input_dir.resolve()}")
    print(f"Output  : {output_dir.resolve()}")
    print(f"Che do  : {mode}")
    print("-" * 60)

    print("Dang tai model PP-OCRv5...")
    t0 = time.time()
    ocr = load_model()
    print(f"Model san sang ({time.time() - t0:.1f}s)\n")

    success, errors = 0, []

    for idx, img_path in enumerate(images, 1):
        print(f"[{idx:>3}/{len(images)}] {img_path.name} ... ", end="", flush=True)
        t_start = time.time()
        try:
            result  = process_image(ocr, img_path)
            elapsed = time.time() - t_start

            out_file = output_dir / (img_path.stem + ".json")
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            n = len(result["ocr"])
            print(f"OK ({elapsed:.2f}s) -> {n} vung text")
            success += 1
        except Exception as e:
            elapsed = time.time() - t_start
            errors.append((img_path.name, str(e)))
            print(f"LOI ({elapsed:.2f}s): {e}")

    print("\n" + "=" * 60)
    print(f"Thanh cong : {success}/{len(images)} anh")
    if errors:
        print(f"That bai   : {len(errors)} anh")
        for name, err in errors:
            print(f"  - {name}: {err}")
    print(f"\nJSON da luu tai: {output_dir.resolve()}")


if __name__ == "__main__":
    main()