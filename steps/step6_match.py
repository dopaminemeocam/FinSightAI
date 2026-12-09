"""
steps/step6_match.py
─────────────────────
STEP 6: MATCHING – put the OCR lines into table cells + collect the text outside the tables
  - pages without tables: all text becomes outside text
  - the crop offset comes from the YOLO table index in the crop file name (no size-based guessing)
"""

import re
import statistics
from pathlib import Path

from utils.common import (
    load_json, save_json, fix_bbox,
    get_center, point_in_bbox, compute_iou, center_distance,
    Timer, print_step_banner, print_summary, setup_logger,
    clean_number_text,
)


TABLE_PATTERN = re.compile(r'^(.+?)_table_(\d+)$')


def _parse_table_filename(stem: str) -> tuple[str, int]:
    """Crop file stem -> (source page stem, table index)."""
    match = TABLE_PATTERN.match(stem)
    if match:
        return match.group(1), int(match.group(2))
    return stem, 0


# ─── BUILD CELLS FROM STRUCTURE ───────────────────────────────────────────────

def _build_cells(structure_objects: list) -> list[dict]:
    rows = [o for o in structure_objects if o["label"] == "table row"]
    columns = [o for o in structure_objects if o["label"] == "table column"]
    spans = [o for o in structure_objects if o["label"] == "table spanning cell"]

    cells = []
    covered = set()

    for s in spans:
        row_nums = s.get("row_nums", [])
        col_nums = s.get("column_nums", [])
        if not row_nums or not col_nums:
            continue
        for r in row_nums:
            for c in col_nums:
                covered.add((r, c))
        cells.append({
            "position": [min(row_nums), min(col_nums), len(row_nums), len(col_nums)],
            "bbox": fix_bbox(s.get("bbox", [0, 0, 0, 0])),
        })

    for i, row in enumerate(rows):
        r_bbox = fix_bbox(row.get("bbox", [0, 0, 0, 0]))
        for j, col in enumerate(columns):
            if (i, j) in covered:
                continue
            c_bbox = fix_bbox(col.get("bbox", [0, 0, 0, 0]))
            bbox = [c_bbox[0], r_bbox[1], c_bbox[2], r_bbox[3]]
            cells.append({
                "position": [i, j, 1, 1],
                "bbox": bbox,
            })

    return cells


def _get_table_bbox(cells: list[dict]) -> list[int] | None:
    """Bounding box around all cells."""
    if not cells:
        return None
    xs = [c["bbox"][0] for c in cells] + [c["bbox"][2] for c in cells]
    ys = [c["bbox"][1] for c in cells] + [c["bbox"][3] for c in cells]
    return [min(xs), min(ys), max(xs), max(ys)]


# ─── GROUP TEXT BY LINE ───────────────────────────────────────────────────────

def _group_by_line(items: list[tuple], y_thresh: int = 10) -> list[list]:
    lines = []
    for bbox, text in items:
        cy = (bbox[1] + bbox[3]) / 2
        placed = False
        for line in lines:
            if abs(cy - line["y"]) < y_thresh:
                line["items"].append((bbox, text))
                placed = True
                break
        if not placed:
            lines.append({"y": cy, "items": [(bbox, text)]})
    lines.sort(key=lambda l: l["y"])
    return [sorted(l["items"], key=lambda x: x[0][0]) for l in lines]


def _build_text(items: list[tuple]) -> str:
    lines = _group_by_line(items)
    return "\n".join(" ".join(t for _, t in line) for line in lines)


# ─── MATCH TEXT → CELLS ───────────────────────────────────────────────────────

def _get_offset_by_table_index(table_idx: int, yolo_tables: list[dict]) -> tuple[int, int, int]:
    """
    EXACT offset of a table from table_idx (taken from the crop file name, e.g. "..._table_01" → 1).
    Step 4 sorts the table boxes by (y, x) and crops them in that order as _table_00, _table_01, ...,
    so yolo_tables[table_idx]["bbox"] IS the crop's offset. (Guessing by size picked the wrong table when two
    tables on a page had similar sizes - common in financial reports, e.g. TÀI SẢN and NGUỒN VỐN.)
    """
    if not yolo_tables or table_idx < 0 or table_idx >= len(yolo_tables):
        return 0, 0, -1
    bbox = fix_bbox(yolo_tables[table_idx]["bbox"])
    return bbox[0], bbox[1], table_idx


def _build_row_col_centers(cells: list[dict]) -> tuple[dict, dict]:
    """Row y-centres and column x-centres from the 1x1 (non-spanning) cells, used for nearest-centre matching.
    -> ({row_idx: y_center}, {col_idx: x_center})"""
    row_ys: dict[int, list[float]] = {}
    col_xs: dict[int, list[float]] = {}
    for c in cells:
        r, col, rs, cs = c["position"]
        bbox = c["bbox"]
        cy = (bbox[1] + bbox[3]) / 2
        cx = (bbox[0] + bbox[2]) / 2
        if rs == 1:
            row_ys.setdefault(r, []).append(cy)
        if cs == 1:
            col_xs.setdefault(col, []).append(cx)
    row_centers = {r: sum(v) / len(v) for r, v in row_ys.items()}
    col_centers = {c: sum(v) / len(v) for c, v in col_xs.items()}
    return row_centers, col_centers


def _cell_at(cells_by_pos: dict, row_idx: int, col_idx: int, cells: list[dict]):
    """Cell covering (row_idx, col_idx), spanning cells included."""
    key = (row_idx, col_idx)
    if key in cells_by_pos:
        return cells_by_pos[key]
    # fallback: a spanning cell covering this position
    for c in cells:
        r, col, rs, cs = c["position"]
        if r <= row_idx < r + rs and col <= col_idx < col + cs:
            return c
    return None


def _split_tall_rows(cells: list[dict], inside_items: list[dict],
                      min_gap: float = 15, height_ratio: float = 1.5,
                      max_extra_rows_per_row: int = 2) -> list[dict]:
    """
    NOT CALLED (see _match): fixes the structure model counting TOO FEW rows. When a label wraps over 2 lines,
    the model sometimes merges 2 printed lines into one "table row" (unusually tall), shifting everything below.
    Rows taller than height_ratio x the median are split where the OCR items inside form >= 2 clusters in y
    (gap > min_gap); later rows are pushed down. Spanning cells on a split row are not handled.
    """
    if not cells:
        return cells

    rows: dict[int, list[dict]] = {}
    for c in cells:
        rows.setdefault(c["position"][0], []).append(c)

    row_info = {}
    for r, rc in rows.items():
        y1 = min(c["bbox"][1] for c in rc)
        y2 = max(c["bbox"][3] for c in rc)
        row_info[r] = (y1, y2, y2 - y1)

    heights = [h for _, _, h in row_info.values()]
    if len(heights) < 3:
        return cells
    median_h = statistics.median(heights)
    if median_h <= 0:
        return cells

    # skip the header row (row 0 is naturally tall with 2-line column titles) and the LAST row (usually the
    # total, often inflated by whitespace/rules above it); splitting those caused new errors before
    max_row_idx = max(row_info.keys())
    candidate_rows = [r for r in row_info if r != 0 and r != max_row_idx]

    tall_rows = sorted(
        [r for r in candidate_rows if row_info[r][2] > height_ratio * median_h],
        reverse=True,
    )
    if not tall_rows:
        return cells

    for r in tall_rows:
        y1, y2, h = row_info[r]
        item_ys = []
        for it in inside_items:
            icy = (it["bbox"][1] + it["bbox"][3]) / 2
            if y1 <= icy <= y2:
                item_ys.append(icy)
        if len(item_ys) < 2:
            continue
        item_ys.sort()

        gap_thresh = max(min_gap, median_h * 0.35)
        clusters = [[item_ys[0]]]
        for y in item_ys[1:]:
            if y - clusters[-1][-1] > gap_thresh:
                clusters.append([y])
            else:
                clusters[-1].append(y)

        n_new = min(len(clusters) - 1, max_extra_rows_per_row)
        if n_new < 1:
            continue

        split_ys = []
        for i in range(n_new):
            split_ys.append((clusters[i][-1] + clusters[i + 1][0]) / 2)
        boundaries = [y1] + split_ys + [y2]

        # push the following rows down to make room
        for c in cells:
            if c["position"][0] > r:
                c["position"][0] += n_new

        old_row_cells = rows[r]
        new_cells_for_row = []
        for c in old_row_cells:
            col, colspan = c["position"][1], c["position"][3]
            x1, x2 = c["bbox"][0], c["bbox"][2]
            for k in range(n_new + 1):
                new_cells_for_row.append({
                    "position": [r + k, col, 1, colspan],
                    "bbox": [x1, boundaries[k], x2, boundaries[k + 1]],
                })

        cells = [c for c in cells if c not in old_row_cells] + new_cells_for_row

    return cells


def _match(cells: list[dict], ocr_items: list[dict], offset_x: int = 0, offset_y: int = 0):
    """Assign OCR lines to cells. -> (cells_with_text, outside_items).

    Uses the nearest row centre + nearest column centre instead of requiring the item centre to lie INSIDE the
    row/column box: boundaries from the structure model drift a few pixels on dense tables, while the right
    row/column centre is almost always the closest one.
    """
    for cell in cells:
        cell["_texts"] = []

    table_bbox = _get_table_bbox(cells)

    if not cells or not table_bbox:
        return cells, ocr_items

    inside_items = []
    outside_items = []

    for item in ocr_items:
        bbox = fix_bbox(item.get("bbox", [0, 0, 0, 0]))
        shifted_bbox = [bbox[0]-offset_x, bbox[1]-offset_y, bbox[2]-offset_x, bbox[3]-offset_y]
        cx, cy = get_center(shifted_bbox)
        if point_in_bbox((cx, cy), table_bbox):
            text = clean_number_text(item["text"])
            inside_items.append({"text": text, "bbox": shifted_bbox, "orig_bbox": bbox})
        else:
            outside_items.append(item)

    # _split_tall_rows() is disabled because it over-splits rows; kept for reference only.
    # cells = _split_tall_rows(cells, inside_items)
    for cell in cells:
        cell.setdefault("_texts", [])

    row_centers, col_centers = _build_row_col_centers(cells)
    cells_by_pos = {(c["position"][0], c["position"][1]): c for c in cells}

    for item in inside_items:
        bbox = item["bbox"]
        cx, cy = get_center(bbox)
        best = None

        if row_centers and col_centers:
            row_idx = min(row_centers, key=lambda r: abs(cy - row_centers[r]))
            col_idx = min(col_centers, key=lambda c: abs(cx - col_centers[c]))
            best = _cell_at(cells_by_pos, row_idx, col_idx, cells)

        if best is None:
            # fallback (only when the table has no 1x1 cell)
            best = max(cells, key=lambda c: compute_iou(bbox, c["bbox"]), default=None)
            if best is None or compute_iou(bbox, best["bbox"]) == 0:
                best = min(cells, key=lambda c: center_distance(bbox, c["bbox"]), default=None)

        if best is not None:
            best["_texts"].append((bbox, item["text"]))
            # keep every OCR line with its coordinates: step 10 rebuilds rows from Y instead of line order
            best.setdefault("_items", []).append(
                {"text": item["text"], "bbox": [round(v) for v in bbox]})

    for cell in cells:
        cell["text"] = _build_text(cell.pop("_texts"))
        cell["items"] = cell.pop("_items", [])

    return cells, outside_items


def run(
    structure_dir: Path,
    merged_ocr_dir: Path,
    yolo_detect_dir: Path,
    output_cells_dir: Path,
    output_outside_dir: Path,
    skip_existing: bool = True,
    log_path: Path | None = None,
) -> dict:
    """Structure + OCR → cells JSON + outside text JSON. -> {"success", "error", "skipped"}."""
    log = setup_logger("match", log_path)
    print_step_banner(6, "MATCHING – OCR into table cells + outside text")

    output_cells_dir.mkdir(parents=True, exist_ok=True)
    output_outside_dir.mkdir(parents=True, exist_ok=True)

    all_source_images = {f.stem for f in merged_ocr_dir.glob("*.json")}     # every page with OCR

    struct_by_source: dict[str, list[Path]] = {}                            # structure files per page
    for struct_path in sorted(structure_dir.glob("*.json")):
        source_stem, _ = _parse_table_filename(struct_path.stem)
        struct_by_source.setdefault(source_stem, []).append(struct_path)

    log.info("Source pages: %d", len(all_source_images))
    log.info("Pages with tables (structure): %d", len(struct_by_source))
    log.info("Pages without tables: %d", len(all_source_images - set(struct_by_source)))

    success = error = skipped = 0
    timer = Timer()
    
    outside_accumulator: dict[str, list] = {}

    # ─── PART 1: PAGES WITH TABLES ────────────────────────────────────────────
    for source_stem, struct_paths in struct_by_source.items():
        log.info("Processing source: %s (%d tables)", source_stem, len(struct_paths))
        
        ocr_path = merged_ocr_dir / (source_stem + ".json")
        detect_path = yolo_detect_dir / (source_stem + ".json")
        
        if not ocr_path.exists():
            log.warning("  SKIP – OCR not found: %s", ocr_path.name)
            skipped += len(struct_paths)
            continue
        
        ocr_items = load_json(ocr_path).get("ocr", [])
        yolo_tables = []
        if detect_path.exists():
            yolo_tables = load_json(detect_path).get("tables", [])
        else:
            log.warning("  ⚠  YOLO detect file not found: %s", detect_path.name)

        for struct_path in struct_paths:
            out_cells_path = output_cells_dir / struct_path.name
            
            if skip_existing and out_cells_path.exists():
                log.info("  SKIP %s", struct_path.name)
                skipped += 1
                continue
            
            try:
                cells = _build_cells(load_json(struct_path))
                if not cells:
                    log.warning("  ⚠  %s – no cells, skipped", struct_path.name)
                    continue

                # table_idx from the crop file name ("..._table_01" -> 1) -> the real offset from step 4
                _, table_idx = _parse_table_filename(struct_path.stem)
                offset_x, offset_y, matched_idx = _get_offset_by_table_index(table_idx, yolo_tables)
                
                if matched_idx >= 0:
                    log.info("  MATCH %s → offset=(%d,%d) (YOLO table index=%d)",
                            struct_path.name, offset_x, offset_y, matched_idx)
                else:
                    log.warning("  MATCH %s → no matching YOLO table (table_idx=%d), offset=(0,0)",
                               struct_path.name, table_idx)
                
                cells, outside = _match(cells, ocr_items, offset_x, offset_y)
                cells.sort(key=lambda c: (c["position"][0], c["position"][1]))
                
                save_json({"cells": cells}, out_cells_path)
                log.info("    → %d cells  |  %d outside items (from this table)", 
                        len(cells), len(outside))
                
                outside_accumulator.setdefault(source_stem, []).extend(outside)
                success += 1
                
            except Exception as exc:
                log.error("  ✖  %s → %s", struct_path.name, exc)
                error += 1
    
    # ─── PART 2: PAGES WITHOUT TABLES (all text → outside) ────────────────────
    sources_without_tables = all_source_images - set(struct_by_source.keys())
    
    if sources_without_tables:
        log.info("\n" + "="*50)
        log.info("PAGES WITHOUT TABLES (all text → outside)")
        log.info("="*50)
        
        for source_stem in sources_without_tables:
            ocr_path = merged_ocr_dir / (source_stem + ".json")
            
            if not ocr_path.exists():
                log.warning("  SKIP %s – OCR not found", source_stem)
                continue
            
            try:
                ocr_items = load_json(ocr_path).get("ocr", [])
                log.info("  NO-TABLE %s → %d text items → outside", source_stem, len(ocr_items))
                
                outside_accumulator.setdefault(source_stem, []).extend(ocr_items)
                # empty cells file marks the page as processed
                empty_cells_path = output_cells_dir / (source_stem + "_no_tables.json")
                save_json({"cells": [], "note": "No tables detected in this image"}, empty_cells_path)
                
                success += 1
                
            except Exception as exc:
                log.error("  ✖  %s → %s", source_stem, exc)
                error += 1

    # ─── SAVE OUTSIDE TEXT (de-duplicated) ────────────────────────────────────
    for source_stem, items in outside_accumulator.items():
        seen = set()
        unique = []
        for it in items:
            key = (it["text"], tuple(it.get("bbox", [])))
            if key not in seen:
                seen.add(key)
                unique.append(it)
        
        out_path = output_outside_dir / (source_stem + "_outside.json")
        save_json({
            "ocr": unique,
            "note": f"Extracted from image {source_stem}",
            "total_items": len(unique)
        }, out_path)
        log.info("Outside saved: %s → %d items", source_stem, len(unique))

    print_summary(success, len(all_source_images), timer.elapsed_str())
    return {"success": success, "error": error, "skipped": skipped}
