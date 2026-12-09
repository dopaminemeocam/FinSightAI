"""
paddleocr_vl_recognize.py - run PaddleOCR-VL in text-spotting mode (one box per text line) on a folder of images and write one JSON per image:
{"ocr": [{"text": ..., "bbox": [x1, y1, x2, y2]}, ...]} (the input of evaluation/ocr/evaluate_*.py).

    python evaluation/ocr/run_models/paddleocr_vl_recognize.py --input <images> --output <json_folder>

pip install "paddleocr[doc-parser]" (PaddleOCR >= 3.4, PaddleOCR-VL 1.5 or later for the spotting task),
with paddlepaddle-gpu. Spotting runs the vision-language model on the whole image without layout detection.
"""

# ============================================================
#   SUA DUONG DAN O DAY (hoac dung --input / --output)
# ============================================================

INPUT_DIR   = ""
OUTPUT_DIR  = ""

# Nhan dien MOT anh cu the (de trong "" = xu ly toan bo folder)
SINGLE_FILE = ""

DEVICE = "gpu"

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

PIPELINE_VERSION = "v1.5"
PROMPT_LABEL     = "spotting"

TEXT_KEYS = ("text", "rec_text", "block_content", "content")
BOX_KEYS  = ("bbox", "box", "rec_box", "poly", "rec_poly", "points", "block_bbox", "coordinate")


def load_model(device):
    from paddleocr import PaddleOCRVL
    return PaddleOCRVL(pipeline_version=PIPELINE_VERSION, use_layout_detection=False,
                       device="gpu:0" if device == "gpu" else "cpu")


def _to_plain(obj):
    """numpy arrays / numbers -> plain Python lists / floats."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _is_box(v):
    if not isinstance(v, (list, tuple)) or not v:
        return False
    if all(isinstance(x, (int, float)) for x in v):
        return len(v) in (4, 8)
    return all(isinstance(p, (list, tuple)) and len(p) == 2 for p in v) and len(v) >= 3


def _collect(node, out):
    """Every dict that holds a text and a box (spotting lines), anywhere in the result."""
    if isinstance(node, dict):
        text = next((node[k] for k in TEXT_KEYS if isinstance(node.get(k), str)), None)
        box  = next((node[k] for k in BOX_KEYS if _is_box(node.get(k))), None)
        if text is not None and box is not None:
            out.append((text, box))
            return
        texts = node.get("rec_texts")
        boxes = node.get("rec_boxes") or node.get("rec_polys")
        if isinstance(texts, list) and isinstance(boxes, list) and len(texts) == len(boxes):
            out.extend(zip(texts, boxes))
            return
        for v in node.values():
            _collect(v, out)
    elif isinstance(node, list):
        for v in node:
            _collect(v, out)


def process_image(pipeline, image_path: Path) -> dict:
    output = list(pipeline.predict(input=str(image_path), prompt_label=PROMPT_LABEL))
    res = _to_plain(output[0].json)

    found = []
    _collect(res, found)

    ocr_list = []
    for text, box in found:
        text = (text or "").strip()
        if not text:
            continue
        flat = box if isinstance(box[0], (int, float)) else box
        if isinstance(flat[0], (int, float)) and len(flat) == 8:
            flat = [flat[i:i + 2] for i in range(0, 8, 2)]
        ocr_list.append({"text": text, "bbox": to_xyxy(flat)})

    if not ocr_list:
        raise RuntimeError("khong tim thay dong text nao trong ket qua spotting")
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
    ap.add_argument("--device", default=DEVICE, choices=["gpu", "cpu"])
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
    print("  PaddleOCR-VL (spotting) -> JSON (text + bbox)")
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
