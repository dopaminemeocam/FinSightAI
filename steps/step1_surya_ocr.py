"""
steps/step1_surya_ocr.py
────────────────────────
STEP 1: OCR every image with Surya
  - recognises ALL text (numbers included) + bbox
  - output: <stem>.json  {"ocr": [{"text": str, "bbox": [x1,y1,x2,y2]}]}
"""

import html
import os
import re
import time
from pathlib import Path
from PIL import Image

from utils.common import (
    IMAGE_EXTS, collect_images, save_json,
    Timer, print_step_banner, print_summary, setup_logger,
)


_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")


def _strip_html(text: str) -> str:
    """Surya marks formatting with HTML tags (<b>bold</b>, <i>, <sup>, <br>...): drop the tags, keep the text,
    decode entities such as &amp;, and collapse whitespace. A lone "<" (e.g. "<5%") is not a tag and is kept."""
    text = re.sub(r"<br\s*/?>", " ", text or "", flags=re.I)      # line break -> space
    text = _HTML_TAG.sub("", text)                                    # other tags: removed (no space, "T<b>ổ</b>ng")
    return " ".join(html.unescape(text).split())


def _setup_gpu(gpu_device: int, batch_size: int, use_float16: bool):
    import torch

    if gpu_device == -1:
        print("  ⚠  Running on CPU")
        return torch.device("cpu")

    if not torch.cuda.is_available():
        print("  ⚠  CUDA not available → falling back to CPU")
        return torch.device("cpu")

    idx = min(gpu_device, torch.cuda.device_count() - 1)
    device = torch.device(f"cuda:{idx}")
    torch.cuda.set_device(device)

    name = torch.cuda.get_device_name(idx)
    vram = torch.cuda.get_device_properties(idx).total_memory / 1024**3
    prec = "float16" if use_float16 else "float32"
    print(f"  🖥  GPU [{idx}] {name}  |  VRAM {vram:.1f} GB  |  {prec}")
    return device


def _set_surya_env(device, batch_size: int, use_float16: bool):
    os.environ["TORCH_DEVICE"]           = str(device)
    os.environ["RECOGNITION_BATCH_SIZE"] = str(batch_size if device.type == "cuda" else 1)
    os.environ["DETECTOR_BATCH_SIZE"]    = str(batch_size if device.type == "cuda" else 1)
    if use_float16 and device.type == "cuda":
        os.environ["RECOGNITION_DTYPE"] = "float16"
        os.environ["DETECTOR_DTYPE"]    = "float16"


def _load_surya_models():
    from surya.foundation  import FoundationPredictor
    from surya.detection   import DetectionPredictor
    from surya.recognition import RecognitionPredictor

    foundation = FoundationPredictor()
    det = DetectionPredictor()
    rec = RecognitionPredictor(foundation)
    return rec, det


def _ocr_image(rec_pred, det_pred, img_path: Path) -> dict:
    from surya.common.surya.schema import TaskNames

    img = Image.open(img_path).convert("RGB")
    preds = rec_pred(
        [img],
        task_names=[TaskNames.ocr_with_boxes],
        det_predictor=det_pred,
        highres_images=[img],
    )
    ocr_list = []
    for line in preds[0].text_lines:
        text = _strip_html(line.text)
        if text:
            ocr_list.append({"text": text, "bbox": [int(v) for v in line.bbox]})

    ocr_list.sort(key=lambda r: (r["bbox"][1] // 20, r["bbox"][0]))     # top → bottom, left → right
    return {"ocr": ocr_list}


def run(
    input_dir:    Path,
    output_dir:   Path,
    gpu_device:   int  = 0,
    batch_size:   int  = 4,
    use_float16:  bool = True,
    supported_exts: set = None,
    single_file:  str  = "",
    skip_existing: bool = True,
    log_path:     Path | None = None,
) -> dict:
    """Run Surya OCR on every image in input_dir. -> {"success", "error", "skipped"}."""
    log = setup_logger("surya_ocr", log_path)
    print_step_banner(1, "SURYA OCR – text + bbox for the whole page")

    output_dir.mkdir(parents=True, exist_ok=True)
    images = collect_images(input_dir, supported_exts or IMAGE_EXTS, single_file)
    if not images:
        log.warning("No images found in: %s", input_dir)
        return {"success": 0, "error": 0, "skipped": 0}

    log.info("Images to process: %d", len(images))
    device = _setup_gpu(gpu_device, batch_size, use_float16)
    _set_surya_env(device, batch_size, use_float16)

    log.info("Loading Surya models …")
    t0 = time.time()
    rec_pred, det_pred = _load_surya_models()
    log.info("Models ready (%.1fs)", time.time() - t0)

    success = error = skipped = 0
    timer = Timer()

    for i, img_path in enumerate(images, 1):
        out_path = output_dir / (img_path.stem + ".json")
        if skip_existing and out_path.exists():
            log.info("[%d/%d] SKIP  %s", i, len(images), img_path.name)
            skipped += 1
            continue

        log.info("[%d/%d] OCR   %s", i, len(images), img_path.name)
        t_img = time.time()
        try:
            result = _ocr_image(rec_pred, det_pred, img_path)
            save_json(result, out_path)
            log.info("       → %d text regions  (%.2fs)", len(result["ocr"]), time.time() - t_img)
            success += 1
        except Exception as exc:
            log.error("       ✖  %s  (%.2fs)", exc, time.time() - t_img)
            error += 1

    print_summary(success, len(images) - skipped, timer.elapsed_str())
    return {"success": success, "error": error, "skipped": skipped}
