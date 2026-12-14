"""
steps/step5_table_structure.py
───────────────────────────────
STEP 5: table structure recognition (rows / columns / spanning cells)
  - runs Table Transformer on every crop from step 4
  - refines the boxes so cells are adjacent and do not overlap
  - validates the result (implausible structures are saved as an empty list)
  - frees the model cache at the end
"""

import weakref
from pathlib import Path

import cv2
from PIL import Image

from utils.common import (
    overlap_ratio_x, overlap_ratio_y, save_json, Timer,
    print_step_banner, print_summary, setup_logger,
)

try:  # single source of truth for the confidence threshold (config/settings.py)
    from config.settings import TABLE_STRUCT_SCORE_THRESH as DEFAULT_SCORE_THRESH
except Exception:
    DEFAULT_SCORE_THRESH = 0.5

MAX_ROWS = 60          # more rows than this -> invalid structure
MAX_COLS = 40          # more columns than this -> invalid structure
MIN_ROWS = 1
MIN_COLS = 1


# ─── NMS + REFINE ─────────────────────────────────────────────────────────────

def _box_area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _intersection_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _iob(a, b):
    inter = _intersection_area(a, b)
    return inter / min(_box_area(a), _box_area(b)) if min(_box_area(a), _box_area(b)) > 0 else 0.0


def _filter_small(objects, min_size=5):
    return [o for o in objects if (o["bbox"][2]-o["bbox"][0]) >= min_size and (o["bbox"][3]-o["bbox"][1]) >= min_size]


def _nms_by_iob(objects, thresh=0.8):
    objects = sorted(objects, key=lambda o: o["score"], reverse=True)
    keep = []
    for obj in objects:
        if not any(_iob(obj["bbox"], k["bbox"]) >= thresh for k in keep):
            keep.append(obj)
    return keep


def _refine_rows_columns(rows, columns):
    rows    = _nms_by_iob(rows,    0.8)
    columns = _nms_by_iob(columns, 0.8)

    rows.sort(key=lambda r: (r["bbox"][1]+r["bbox"][3])/2)
    columns.sort(key=lambda c: (c["bbox"][0]+c["bbox"][2])/2)

    if not rows or not columns:
        return rows, columns

    tx = min(c["bbox"][0] for c in columns)
    bx = max(c["bbox"][2] for c in columns)
    ty = min(r["bbox"][1] for r in rows)
    by = max(r["bbox"][3] for r in rows)

    for r in rows:
        r["bbox"][0], r["bbox"][2] = tx, bx
    for c in columns:
        c["bbox"][1], c["bbox"][3] = ty, by

    # snap row midpoints
    for i in range(1, len(rows)):
        mid = int((rows[i-1]["bbox"][3] + rows[i]["bbox"][1]) / 2)
        rows[i-1]["bbox"][3] = mid
        rows[i]["bbox"][1]   = mid
    rows[0]["bbox"][1]  = ty
    rows[-1]["bbox"][3] = by

    # snap column midpoints
    for i in range(1, len(columns)):
        mid = int((columns[i-1]["bbox"][2] + columns[i]["bbox"][0]) / 2)
        columns[i-1]["bbox"][2] = mid
        columns[i]["bbox"][0]   = mid
    columns[0]["bbox"][0]  = tx
    columns[-1]["bbox"][2] = bx

    return rows, columns


def _refine_spanning_cells(spans, rows, columns):
    refined = []
    for s in spans:
        row_nums = [i for i, r in enumerate(rows)    if overlap_ratio_y(s["bbox"], r["bbox"]) >= 0.5]
        col_nums = [j for j, c in enumerate(columns) if overlap_ratio_x(s["bbox"], c["bbox"]) >= 0.5]

        if not row_nums or not col_nums:
            continue
        if len(row_nums) == 1 and len(col_nums) == 1:
            continue

        s["row_nums"]    = row_nums
        s["column_nums"] = col_nums
        s["bbox"] = [
            min(columns[j]["bbox"][0] for j in col_nums),
            min(rows[i]["bbox"][1]    for i in row_nums),
            max(columns[j]["bbox"][2] for j in col_nums),
            max(rows[i]["bbox"][3]    for i in row_nums),
        ]
        refined.append(s)

    refined.sort(key=lambda s: s["score"], reverse=True)
    final = []
    for s in refined:
        conflict = any(
            set(s["row_nums"]) & set(k["row_nums"]) and set(s["column_nums"]) & set(k["column_nums"])
            for k in final
        )
        if not conflict:
            final.append(s)
    return final


def _validate_structure(rows, columns, spans):
    """Is the structure plausible? -> (rows, columns, spans, is_valid)."""
    n_rows, n_cols = len(rows), len(columns)
    invalid = [], [], [], False
    if not (MIN_ROWS <= n_rows <= MAX_ROWS and MIN_COLS <= n_cols <= MAX_COLS):
        return invalid
    # many rows/columns in a small crop -> average row height / column width under 5 px -> broken result
    avg_row_height = (rows[-1]["bbox"][3] - rows[0]["bbox"][1]) / n_rows
    avg_col_width = (columns[-1]["bbox"][2] - columns[0]["bbox"][0]) / n_cols
    if avg_row_height < 5 or avg_col_width < 5:
        return invalid
    return rows, columns, spans, True


# ─── MODEL CACHE (weakref: freed automatically) ───────────────────────────────

_model_cache = weakref.WeakValueDictionary()


def _get_model(model_path: str, device: str):
    """Model from the cache (weak references, freed automatically)."""
    key = (model_path, device)
    if key in _model_cache:
        return _model_cache[key]
    
    from table_transformer import TableExtractionPipeline
    model = TableExtractionPipeline(
        det_device=device,
        str_device=device,
        det_model_path=None,
        str_model_path=model_path,
    )
    _model_cache[key] = model
    return model


def _clear_model_cache():
    """Free the whole model cache."""
    _model_cache.clear()


# ─── INFERENCE ────────────────────────────────────────────────────────────────

def _run_structure(model, img_path: Path, score_thresh: float) -> list[dict]:
    img_cv  = cv2.imread(str(img_path))
    if img_cv is None:
        raise ValueError(f"Cannot read image: {img_path}")
    
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)

    result  = model.recognize(img_pil, out_objects=True)
    objects = [o for o in result["objects"] if o["score"] >= score_thresh]
    objects = _filter_small(objects, 5)

    rows    = [o for o in objects if o["label"] == "table row"]
    columns = [o for o in objects if o["label"] == "table column"]
    spans   = [o for o in objects if o["label"] == "table spanning cell"]

    rows, columns = _refine_rows_columns(rows, columns)
    spans         = _refine_spanning_cells(spans, rows, columns)
    
    rows, columns, spans, is_valid = _validate_structure(rows, columns, spans)
    if not is_valid:
        return []                      # empty structure instead of a broken one

    final = []
    for o in rows + columns + spans:
        obj = {
            "label": o["label"],
            "bbox":  list(map(int, o["bbox"])),
            "score": float(o["score"]),
        }
        if o["label"] == "table spanning cell":
            obj["row_nums"]    = o.get("row_nums", [])
            obj["column_nums"] = o.get("column_nums", [])
        final.append(obj)

    return final


def run(
    crops_dir:    Path,
    output_dir:   Path,
    model_path:   Path,
    device:       str   = "cpu",
    score_thresh: float = DEFAULT_SCORE_THRESH,
    skip_existing: bool = True,
    log_path:     Path | None = None,
) -> dict:
    """Table structure from the crops. -> {"success", "error", "skipped", "invalid"}."""
    log = setup_logger("table_structure", log_path)
    print_step_banner(5, "TABLE STRUCTURE – rows / columns / spans")

    output_dir.mkdir(parents=True, exist_ok=True)
    crop_images = sorted(
        p for p in crops_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not crop_images:
        log.warning("No crops found in: %s", crops_dir)
        return {"success": 0, "error": 0, "skipped": 0, "invalid": 0}

    log.info("Crops to process: %d", len(crop_images))
    log.info("Loading the Table Transformer model …")

    model = _get_model(str(model_path), device)
    log.info("Model ready (validation: max_rows=%d, max_cols=%d)", MAX_ROWS, MAX_COLS)

    success = error = skipped = invalid = 0
    timer = Timer()

    for i, crop_path in enumerate(crop_images, 1):
        out_path = output_dir / (crop_path.stem + ".json")

        if skip_existing and out_path.exists():
            log.info("[%d/%d] SKIP  %s", i, len(crop_images), crop_path.name)
            skipped += 1
            continue

        log.info("[%d/%d] STRUCT %s", i, len(crop_images), crop_path.name)
        try:
            structures = _run_structure(model, crop_path, score_thresh)
            
            if not structures:
                log.warning("       ⚠  Validation failed → invalid structure")
                invalid += 1
                save_json([], out_path)            # empty file still marks the crop as processed
                success += 1
                continue

            rows = sum(1 for o in structures if o["label"] == "table row")
            cols = sum(1 for o in structures if o["label"] == "table column")
            spns = sum(1 for o in structures if o["label"] == "table spanning cell")

            save_json(structures, out_path)
            log.info("       → rows=%d  cols=%d  spans=%d", rows, cols, spns)
            success += 1
        except Exception as exc:
            log.error("       ✖  %s", exc)
            error += 1

    _clear_model_cache()
    log.info("Model cache freed")

    print_summary(success, len(crop_images) - skipped, timer.elapsed_str())
    if invalid > 0:
        log.info("   Crops with an invalid structure: %d", invalid)
    
    return {"success": success, "error": error, "skipped": skipped, "invalid": invalid}