"""
steps/step4_yolo_detect.py
───────────────────────────
STEP 4: YOLO – table positions on the page
  - YOLO (ultralytics) detects the bounding box of every table
  - each table is cropped to its own image  →  used by step 5
  - output JSON: <stem>.json  {"tables": [{"bbox": [...], "conf": float, "crop": "file name"}]}
  - output crops: <stem>_table_<n>.jpg (sorted top→bottom, left→right; step 6 relies on this order)
"""

from pathlib import Path

from utils.common import (
    IMAGE_EXTS, save_json, collect_images,
    Timer, print_step_banner, print_summary, setup_logger,
)


def _detect_tables(model, img_path: Path, conf: float, iou: float) -> list[dict]:
    """YOLO inference -> [{"bbox": [x1,y1,x2,y2], "conf": float}]."""
    results = model.predict(
        source=str(img_path),
        conf=conf,
        iou=iou,
        verbose=False,
    )
    tables = []
    for r in results:
        for box in r.boxes:
            xyxy = box.xyxy[0].tolist()
            tables.append({
                "bbox": [int(v) for v in xyxy],
                "conf": float(box.conf[0]),
            })
    return tables


def _crop_and_save(img_path: Path, bbox: list[int], crop_path: Path):
    """Crop bbox from the page image and save it."""
    from PIL import Image
    img = Image.open(img_path).convert("RGB")
    x1, y1, x2, y2 = bbox
    crop = img.crop((max(0, x1), max(0, y1), min(img.width, x2), min(img.height, y2)))
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(str(crop_path), quality=95)


def run(
    input_dir:      Path,
    output_dir:     Path,
    crops_dir:      Path,
    model_path:     Path,
    conf_thresh:    float = 0.25,
    iou_thresh:     float = 0.45,
    device:         str   = "0",
    supported_exts: set   = None,
    skip_existing:  bool  = True,
    log_path:       Path | None = None,
) -> dict:
    """Detect tables, save JSON + table crops. -> {"success", "error", "skipped", "total_tables"}."""
    log = setup_logger("yolo_detect", log_path)
    print_step_banner(4, "YOLO – table detection")

    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    images = collect_images(input_dir, supported_exts or IMAGE_EXTS)

    if not images:
        log.warning("No images found in: %s", input_dir)
        return {"success": 0, "error": 0, "skipped": 0, "total_tables": 0}

    log.info("Loading YOLO model: %s", model_path)
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    model.to(device)
    log.info("YOLO model ready  (conf=%.2f  iou=%.2f)",
             conf_thresh, iou_thresh)

    success = error = skipped = 0
    total_tables = 0
    timer = Timer()

    for i, img_path in enumerate(images, 1):
        out_json = output_dir / (img_path.stem + ".json")

        if skip_existing and out_json.exists():
            log.info("[%d/%d] SKIP  %s", i, len(images), img_path.name)
            skipped += 1
            continue

        log.info("[%d/%d] DETECT %s", i, len(images), img_path.name)
        try:
            tables = _detect_tables(model, img_path, conf_thresh, iou_thresh)

            tables.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))

            for n, tbl in enumerate(tables):
                crop_name = f"{img_path.stem}_table_{n:02d}.jpg"
                crop_path = crops_dir / crop_name
                _crop_and_save(img_path, tbl["bbox"], crop_path)
                tbl["crop"] = crop_name

            save_json({
                "source_image": img_path.name,
                "tables": tables
            }, out_json)

            log.info("       → %d tables detected", len(tables))
            total_tables += len(tables)
            success += 1

        except Exception as exc:
            log.error("       ✖  %s", exc)
            error += 1

    print_summary(success, len(images) - skipped, timer.elapsed_str())
    log.info("Total tables detected: %d", total_tables)
    return {"success": success, "error": error, "skipped": skipped, "total_tables": total_tables}
