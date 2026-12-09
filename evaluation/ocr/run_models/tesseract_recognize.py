"""
tesseract_recognize.py - run Tesseract (pytesseract, Vietnamese model, one box per word) on a folder of images and write one JSON per image:
{"ocr": [{"text": ..., "bbox": [x1, y1, x2, y2]}, ...]} (the input of evaluation/ocr/evaluate_*.py).

    python evaluation/ocr/run_models/tesseract_recognize.py --input <images> --output <json_folder>

Needs the Tesseract program with the Vietnamese language data (Windows: the UB Mannheim installer with
"Vietnamese" ticked; Linux: apt install tesseract-ocr tesseract-ocr-vie) and pip install pytesseract.
Set TESSERACT_CMD below if tesseract is not on the PATH.
"""

# ============================================================
#   SUA DUONG DAN O DAY (hoac dung --input / --output)
# ============================================================

INPUT_DIR   = ""
OUTPUT_DIR  = ""

# Nhan dien MOT anh cu the (de trong "" = xu ly toan bo folder)
SINGLE_FILE = ""

DEVICE = "cpu"

# ============================================================
#   KHONG CAN SUA BEN DUOI
# ============================================================

import sys
import time
import json
from pathlib import Path

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def to_xyxy(points):
    """Polygon [[x, y], ...] or flat [x1, y1, x2, y2] -> integer [x1, y1, x2, y2]."""
    flat = [float(v) for p in points for v in (p if isinstance(p, (list, tuple)) else [p])]
    if len(flat) == 4 and not isinstance(points[0], (list, tuple)):
        x1, y1, x2, y2 = flat
    else:
        xs, ys = flat[0::2], flat[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]

# Duong dan tesseract.exe neu khong co trong PATH, vi du r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSERACT_CMD = ""
LANG   = "vie"
CONFIG = "--oem 1 --psm 3"


def load_model(device):
    import pytesseract
    if TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    if LANG not in pytesseract.get_languages(config=""):
        raise RuntimeError(f"Tesseract chua co du lieu ngon ngu '{LANG}'")
    return pytesseract


def process_image(pytesseract, image_path: Path) -> dict:
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    data = pytesseract.image_to_data(img, lang=LANG, config=CONFIG,
                                     output_type=pytesseract.Output.DICT)

    ocr_list = []
    for i, text in enumerate(data["text"]):
        text = (text or "").strip()
        if not text or float(data["conf"][i]) < 0:
            continue
        x, y = data["left"][i], data["top"][i]
        w, h = data["width"][i], data["height"][i]
        ocr_list.append({"text": text, "bbox": [x, y, x + w, y + h]})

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
    """Command-line arguments; the values at the top of the file are only defaults."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=INPUT_DIR or None, required=not INPUT_DIR, help="folder of images")
    ap.add_argument("--output", default=OUTPUT_DIR or None, required=not OUTPUT_DIR, help="folder for the JSON files")
    ap.add_argument("--single", default=SINGLE_FILE, help="process only this file name (default: whole folder)")
    ap.add_argument("--device", default=DEVICE, choices=["gpu", "cpu"], help="Tesseract only runs on CPU; the option is ignored")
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
    print("  Tesseract (pytesseract) -> JSON (text + bbox)")
    print("=" * 60)
    print(f"Input   : {input_dir.resolve()}")
    print(f"Output  : {output_dir.resolve()}")
    print(f"Che do  : {mode}")
    print(f"Device  : {args.device}")
    print("-" * 60)

    print("Dang tai model...")
    t0 = time.time()
    model = load_model(args.device)
    print(f"Model san sang ({time.time() - t0:.1f}s)\n")

    success = 0
    errors  = []
    times   = []
    t_total_start = time.time()

    for idx, img_path in enumerate(images, 1):
        print(f"[{idx:>3}/{len(images)}] {img_path.name} ... ", end="", flush=True)
        t_start = time.time()
        try:
            result  = process_image(model, img_path)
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
