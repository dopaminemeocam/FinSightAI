"""Shared batch loop for the re-created OCR runner scripts: image folder -> one JSON per image + timing summary.
Output format (same as the other runner scripts): {"ocr": [{"text": ..., "bbox": [x1, y1, x2, y2]}, ...]}."""
import argparse
import json
import sys
import time
from pathlib import Path

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def parse_args(description, extra=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--input", required=True, help="folder of images")
    ap.add_argument("--output", required=True, help="folder for the JSON files")
    ap.add_argument("--single", default="", help="process only this file name (default: whole folder)")
    if extra:
        extra(ap)
    return ap.parse_args()


def sort_reading_order(ocr_list):
    """Top-to-bottom, left-to-right (same rule as the other runner scripts)."""
    ocr_list.sort(key=lambda r: (r["bbox"][1] // 20, r["bbox"][0]))
    return ocr_list


def poly_to_bbox(points):
    """[[x, y], ...] -> [x1, y1, x2, y2] (ints)."""
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def run(name, args, load, process):
    """load() -> model; process(model, image_path) -> {"ocr": [...]}."""
    input_dir, output_dir = Path(args.input), Path(args.output)
    if not input_dir.exists():
        sys.exit(f"Input folder not found: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.single:
        images = [input_dir / args.single]
        if not images[0].exists():
            sys.exit(f"File not found: {images[0]}")
    else:
        images = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXT)
    if not images:
        sys.exit(f"No images in {input_dir}")

    print("=" * 60)
    print(f"  {name} -> JSON (text + bbox)")
    print("=" * 60)
    print(f"Input  : {input_dir.resolve()}\nOutput : {output_dir.resolve()}\nImages : {len(images)}")
    t0 = time.time()
    model = load()
    print(f"Model ready ({time.time() - t0:.1f}s)\n")

    times, errors = [], []
    t_all = time.time()
    for i, img in enumerate(images, 1):
        print(f"[{i:>4}/{len(images)}] {img.name} ... ", end="", flush=True)
        t = time.time()
        try:
            result = process(model, img)
            dt = time.time() - t
            times.append(dt)
            with open(output_dir / (img.stem + ".json"), "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"OK ({dt:.2f}s) -> {len(result['ocr'])} boxes")
        except Exception as e:                                   # keep going, report at the end
            errors.append((img.name, str(e)))
            print(f"ERROR ({time.time() - t:.2f}s): {e}")

    total = time.time() - t_all
    print("\n" + "=" * 60)
    print(f"Done   : {len(times)}/{len(images)} images")
    for n, e in errors:
        print(f"  failed {n}: {e}")
    if times:
        print(f"Average: {sum(times) / len(times):.2f} s/image")
        print(f"Total  : {total:.2f} s (~{int(total // 3600)} h {int(total % 3600 // 60)} min)")
        print(f"Fastest: {min(times):.2f} s   Slowest: {max(times):.2f} s")
    print("=" * 60)
