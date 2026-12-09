"""
paddleocr_recognize_gpu.py - run PaddleOCR PP-OCRv5, server recognition model, GPU on a folder of images and write one JSON per image:
{"ocr": [{"text": ..., "bbox": [x1, y1, x2, y2]}, ...]} (the input of evaluation/ocr/evaluate_*.py).

    python evaluation/ocr/run_models/paddleocr_recognize_gpu.py --input <images> --output <json_folder>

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
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_fraction_of_gpu_memory_to_use"] = "0.5"
import paddle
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
        text_recognition_model_name="PP-OCRv5_server_rec",
        device="gpu",                  # chay GPU
    )
    return ocr


def process_image(ocr, image_path: Path) -> dict:
    results = list(ocr.predict(str(image_path)))
    r = results[0]

    texts  = r["rec_texts"]
    scores = r["rec_scores"]
    boxes  = r["rec_boxes"]

    ocr_list = []
    for text, score, box in zip(texts, scores, boxes):
        text = text.strip()
        if not text:
            continue
        bbox = [int(v) for v in box]
        ocr_list.append({
            "text":  text,
            "bbox":  bbox,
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
    print("  PaddleOCR PP-OCRv5 Server (GPU) -> JSON")
    print("=" * 60)
    print(f"Input   : {input_dir.resolve()}")
    print(f"Output  : {output_dir.resolve()}")
    print(f"Che do  : {mode}")
    print("-" * 60)

    print("Dang tai model PP-OCRv5 Server...")
    t0 = time.time()
    ocr = load_model()
    print(f"Model san sang ({time.time() - t0:.1f}s)\n")

    success = 0
    errors  = []
    times   = []
    t_total_start = time.time()

    for idx, img_path in enumerate(images, 1):
        print(f"[{idx:>3}/{len(images)}] {img_path.name} ... ", end="", flush=True)
        t_start = time.time()
        try:
            result  = process_image(ocr, img_path)
            elapsed = time.time() - t_start
            times.append(elapsed)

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

    t_total = time.time() - t_total_start
    hours   = int(t_total // 3600)
    minutes = int((t_total % 3600) // 60)
    seconds = int(t_total % 60)

    print("\n" + "=" * 60)
    print(f"Thanh cong : {success}/{len(images)} anh")
    if errors:
        print(f"That bai   : {len(errors)} anh")
        for name, err in errors:
            print(f"  - {name}: {err}")

    if times:
        avg = sum(times) / len(times)
        print(f"\nTHOI GIAN TRUNG BINH : {avg:.2f} giay/anh")
        print(f"Tong thoi gian       : {t_total:.2f} giay (~{hours} gio {minutes} phut {seconds} giay)")
        print(f"Nhanh nhat           : {min(times):.2f}s")
        print(f"Cham nhat            : {max(times):.2f}s")

    print(f"\nJSON da luu tai: {output_dir.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
