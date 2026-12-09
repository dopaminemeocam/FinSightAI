"""
vietocr_recognize.py - run VietOCR with an OpenCV text-line detector, GPU on a folder of images and write one JSON per image:
{"ocr": [{"text": ..., "bbox": [x1, y1, x2, y2]}, ...]} (the input of evaluation/ocr/evaluate_*.py).

    python evaluation/ocr/run_models/vietocr_recognize.py --input <images> --output <json_folder>

The recognition code is the original script used for the report; only the command-line arguments were added.
"""
# ============================================================
#   SUA DUONG DAN O DAY
# ============================================================

INPUT_DIR   = ""   # or pass --input
OUTPUT_DIR  = ""   # or pass --output

# Nhan dien MOT anh cu the (de trong "" = xu ly toan bo folder)
SINGLE_FILE = ""

# Model: "vgg_transformer" (chinh xac) | "vgg_seq2seq" (nhanh hon)
MODEL = "vgg_transformer"

# ============================================================
#   KHONG CAN SUA BEN DUOI
# ============================================================

import sys
import time
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def load_predictor(model_name):
    from vietocr.tool.predictor import Predictor
    from vietocr.tool.config import Cfg
    config = Cfg.load_config_from_name(model_name)
    config["cnn"]["pretrained"] = False
    config["predictor"]["beamsearch"] = False
    config["device"] = "cuda:0"       # chay GPU
    return Predictor(config)


def detect_text_regions(image_path: Path):
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise ValueError(f"Khong doc duoc anh: {image_path}")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)

    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15, 8
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 10 or bh < 5:
            continue
        if bw > w * 0.98 and bh > h * 0.5:
            continue
        if bh > h * 0.3:
            continue
        bboxes.append([x, y, x + bw, y + bh])

    bboxes.sort(key=lambda b: (b[1] // 20, b[0]))
    return img_bgr, bboxes


def crop_region(img_bgr, bbox, padding=3):
    x1, y1, x2, y2 = bbox
    h, w = img_bgr.shape[:2]
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)
    crop = img_bgr[y1:y2, x1:x2]
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def process_image(predictor, image_path: Path) -> dict:
    img_bgr, bboxes = detect_text_regions(image_path)

    ocr_list = []
    for bbox in bboxes:
        try:
            crop_pil = crop_region(img_bgr, bbox)
            if crop_pil.width < 5 or crop_pil.height < 5:
                continue
            text = predictor.predict(crop_pil).strip()
            if text:
                ocr_list.append({"text": text, "bbox": bbox})
        except Exception:
            continue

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
    ap.add_argument("--model", default=MODEL, choices=["vgg_transformer", "vgg_seq2seq"])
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
    print("  VietOCR (GPU) -> JSON (text + bbox)")
    print("=" * 60)
    print(f"Input   : {input_dir.resolve()}")
    print(f"Output  : {output_dir.resolve()}")
    print(f"Che do  : {mode}")
    print(f"Model   : {args.model}")
    print("-" * 60)

    print("Dang tai model VietOCR...")
    t0 = time.time()
    predictor = load_predictor(args.model)
    print(f"Model san sang ({time.time() - t0:.1f}s)\n")

    success = 0
    errors  = []
    times   = []
    t_total_start = time.time()

    for idx, img_path in enumerate(images, 1):
        print(f"[{idx:>3}/{len(images)}] {img_path.name} ... ", end="", flush=True)
        t_start = time.time()
        try:
            result  = process_image(predictor, img_path)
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
