"""
surya_recognize.py - run Surya OCR 0.17.x (GPU if available) on a folder of images and write one JSON per image:
{"ocr": [{"text": ..., "bbox": [x1, y1, x2, y2]}, ...]} (the input of evaluation/ocr/evaluate_*.py).

    python evaluation/ocr/run_models/surya_recognize.py --input <images> --output <json_folder>

The recognition code is the original script used for the report; only the command-line arguments were added.
"""
# ============================================================
#   ✏️  SỬA ĐƯỜNG DẪN Ở ĐÂY
# ============================================================

INPUT_DIR   = ""   # or pass --input
OUTPUT_DIR  = ""   # or pass --output

# Nhận diện MỘT ảnh cụ thể (để trống "" = xử lý toàn bộ folder)
SINGLE_FILE = ""

# ============================================================
#   KHÔNG CẦN SỬA BÊN DƯỚI
# ============================================================

import sys
import time
import json
from pathlib import Path
from PIL import Image
from collections import defaultdict

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def load_models():
    from surya.foundation import FoundationPredictor
    from surya.detection import DetectionPredictor
    from surya.recognition import RecognitionPredictor

    foundation = FoundationPredictor()
    det = DetectionPredictor()
    rec = RecognitionPredictor(foundation)
    return rec, det


def process_image(rec_predictor, det_predictor, image_path: Path) -> dict:
    from surya.common.surya.schema import TaskNames

    img = Image.open(image_path).convert("RGB")

    predictions = rec_predictor(
        [img],
        task_names=[TaskNames.ocr_with_boxes],
        det_predictor=det_predictor,
        highres_images=[img],
    )
    pred = predictions[0]

    ocr_list = []
    for line in pred.text_lines:
        text = line.text.strip()
        if not text:
            continue
        bbox = [int(v) for v in line.bbox]  # [x1, y1, x2, y2]
        ocr_list.append({"text": text, "bbox": bbox})

    # Sắp xếp trên→dưới, trái→phải
    ocr_list.sort(key=lambda r: (r["bbox"][1] // 20, r["bbox"][0]))

    return {"ocr": ocr_list}


def collect_images(input_dir: Path, single_file: str):
    if single_file:
        target = input_dir / single_file
        if not target.exists():
            print(f"❌  Không tìm thấy file: {target}")
            sys.exit(1)
        return [target]
    images = sorted([
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
    ])
    if not images:
        print(f"⚠️  Không tìm thấy ảnh nào trong: {input_dir}")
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
        print(f"❌  Folder đầu vào không tồn tại: {input_dir}")
        sys.exit(1)

    images = collect_images(input_dir, args.single)
    mode = f"file đơn: {args.single}" if args.single else f"toàn bộ folder ({len(images)} ảnh)"

    print("=" * 60)
    print("  🔤  Surya OCR 0.17.x → JSON (text + bbox)")
    print("=" * 60)
    print(f"📂  Input   : {input_dir.resolve()}")
    print(f"📁  Output  : {output_dir.resolve()}")
    print(f"🖼️   Chế độ : {mode}")
    print("-" * 60)

    print("⏳  Đang tải model Surya (lần đầu sẽ download ~vài phút)...")
    t0 = time.time()
    rec_predictor, det_predictor = load_models()
    print(f"✅  Model sẵn sàng ({time.time() - t0:.1f}s)\n")

    success, errors = 0, []
    times = []
    t_total_start = time.time()

    for idx, img_path in enumerate(images, 1):
        print(f"[{idx:>3}/{len(images)}] 🔍 {img_path.name} ... ", end="", flush=True)
        t_start = time.time()
        try:
            result  = process_image(rec_predictor, det_predictor, img_path)
            elapsed = time.time() - t_start
            times.append(elapsed)

            out_file = output_dir / (img_path.stem + ".json")
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            n = len(result["ocr"])
            print(f"✅  ({elapsed:.2f}s)  →  {n} vùng text")
            success += 1
        except Exception as e:
            elapsed = time.time() - t_start
            errors.append((img_path.name, str(e)))
            print(f"❌  ({elapsed:.2f}s)  Lỗi: {e}")

    print("\n" + "=" * 60)
    print(f"✔️   Thành công : {success}/{len(images)} ảnh")
    if errors:
        print(f"✖️   Thất bại   : {len(errors)} ảnh")
        for name, err in errors:
            print(f"     - {name}: {err}")
    if times:
        t_total = time.time() - t_total_start
        print(f"\n⏰  Tổng thời gian xử lý : {int(t_total // 60)}m {t_total % 60:.1f}s")
        print(f"⚡  Trung bình / ảnh     : {sum(times) / len(times):.2f}s")
        print(f"    Nhanh nhất          : {min(times):.2f}s")
        print(f"    Chậm nhất           : {max(times):.2f}s")
    print(f"\n📁  JSON đã lưu tại: {output_dir.resolve()}")


if __name__ == "__main__":
    main()