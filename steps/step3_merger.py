"""
steps/step3_merger.py
──────────────────────
STEP 3: MERGE the Paddle numbers into the Surya OCR
  - removes Surya's number entries (Surya reads numbers worse than Paddle)
  - adds Paddle's valid number entries
  - puts back Surya numbers that Paddle missed (long numbers: no digit match; short numbers: no Paddle box
    overlapping them), so no number is lost
  - number text is kept exactly as read (no format conversion; step 6 does the final clean-up)
  - re-sorts by bbox position
  - output: <stem>.json (same schema as Surya)
"""

import re
from pathlib import Path

from utils.common import (
    load_json, save_json, fix_bbox,
    is_numeric_text, bbox_area, compute_iou,
    Timer, print_step_banner, print_summary, setup_logger,
)


def _bbox_sort_key(entry: dict, row_tolerance: int):
    b = fix_bbox(entry.get("bbox", [0, 0, 0, 0]))
    return (b[1] // row_tolerance, b[0])


def _is_valid_numeric(entry: dict, min_bbox_area: int) -> bool:
    return is_numeric_text(entry.get("text", "")) and bbox_area(entry.get("bbox", [])) >= min_bbox_area


def _digits_only(text: str) -> str:
    return re.sub(r"\D", "", text or "")


MIN_DIGITS_FOR_CROSSREF = 4  # numbers shorter than 4 digits (e.g. "5", "17" in the note column) repeat a lot
                             # within a report -> not unique enough for digit matching; they are handled by
                             # position instead (see _covered_by_paddle)
SHORT_OVERLAP_IOU = 0.1      # a short Surya number overlapping a Paddle number by at least this IoU is
                             # considered read by Paddle and is not added again


def _covered_by_paddle(surya_entry: dict, paddle_nums: list[dict]) -> bool:
    """True if some Paddle number box overlaps this Surya box (same position -> same number)."""
    sb = fix_bbox(surya_entry.get("bbox", [0, 0, 0, 0]))
    return any(compute_iou(sb, fix_bbox(p.get("bbox", [0, 0, 0, 0]))) >= SHORT_OVERLAP_IOU
               for p in paddle_nums)


def _attach_reliable_position(paddle_nums: list[dict], surya_numeric: list[dict]) -> tuple[list[dict], set]:
    """
    Found on real data (image MB_CN_2023_41): PaddleOCR bboxes are sometimes COMPLETELY wrong (off by a thousand
    pixels), most likely because PaddleOCR 3.x pre-processes the page (orientation / UVDoc dewarping) so the
    returned coordinates no longer match the original image. Surya reads NUMBERS less accurately (mixes up
    commas/dots) but its POSITIONS are reliable.

    => For every Paddle number (long enough only, see MIN_DIGITS_FOR_CROSSREF), look for Surya numbers with the
    SAME DIGITS (separators removed). If exactly ONE matches on the page, use Surya's bbox (reliable) but KEEP
    Paddle's text (better formatted). Several matches or none -> keep Paddle's bbox (not sure enough).

    Returns (fixed list, set of id() of the Surya items used, so the caller knows which Surya items are
    still unused and avoids duplicates).
    """
    surya_digit_map: dict[str, list[dict]] = {}
    for s in surya_numeric:
        key = _digits_only(s.get("text", ""))
        if len(key) >= MIN_DIGITS_FOR_CROSSREF:
            surya_digit_map.setdefault(key, []).append(s)

    used_surya_ids = set()
    result = []
    for p in paddle_nums:
        key = _digits_only(p.get("text", ""))
        if len(key) >= MIN_DIGITS_FOR_CROSSREF:
            candidates = surya_digit_map.get(key, [])
            if len(candidates) == 1:
                p = dict(p)
                p["bbox"] = candidates[0]["bbox"]
                used_surya_ids.add(id(candidates[0]))
        result.append(p)
    return result, used_surya_ids


# ─── CORE ─────────────────────────────────────────────────────────────────────

def _merge_single(
    surya_path:   Path,
    paddle_path:  Path,
    out_path:     Path,
    row_tolerance: int,
    min_bbox_area: int,
) -> str:
    surya_data  = load_json(surya_path)
    paddle_data = load_json(paddle_path)

    surya_ocr  = surya_data.get("ocr", [])
    paddle_ocr = paddle_data.get("ocr", [])

    # 1. Split Surya's numbers out (kept (a) as position reference for Paddle, (b) as FALLBACK for numbers Paddle
    #    missed entirely - seen in practice: Paddle can miss a whole number column, deleting them loses data)
    original_n     = len(surya_ocr)
    text_only      = [e for e in surya_ocr if not is_numeric_text(e.get("text", ""))]
    surya_numeric  = [e for e in surya_ocr if is_numeric_text(e.get("text", ""))]
    removed_n      = original_n - len(text_only)

    # 2. Valid Paddle numbers (drop noise: bbox too small)
    valid_nums   = [e for e in paddle_ocr if _is_valid_numeric(e, min_bbox_area)]
    noise_n      = sum(1 for e in paddle_ocr if is_numeric_text(e.get("text", "")) and not _is_valid_numeric(e, min_bbox_area))

    # 2b. Replace unreliable Paddle positions with Surya positions when they match
    valid_nums, used_surya_ids = _attach_reliable_position(valid_nums, surya_numeric)
    added_n      = len(valid_nums)

    # 2c. Numbers Surya read but Paddle did NOT -> keep as fallback, text unchanged
    #     - long numbers: no Paddle number with the same digits took this Surya item
    #     - short numbers (note column, small amounts): no Paddle number box overlaps it. Before, short Surya
    #       numbers were always dropped, so a short number Paddle missed (or whose box was under
    #       min_bbox_area) disappeared from the table.
    fallback_from_surya = []
    for s in surya_numeric:
        if id(s) in used_surya_ids:
            continue
        if len(_digits_only(s.get("text", ""))) < MIN_DIGITS_FOR_CROSSREF and _covered_by_paddle(s, valid_nums):
            continue
        fallback_from_surya.append(dict(s))
    fallback_n = len(fallback_from_surya)

    # 3. Merge + sort
    merged = sorted(text_only + valid_nums + fallback_from_surya,
                     key=lambda e: _bbox_sort_key(e, row_tolerance))

    # 4. Save (other Surya fields kept)
    out_data = dict(surya_data)
    out_data["ocr"] = merged
    save_json(out_data, out_path)

    noise_str = f"  [noise_skip={noise_n}]" if noise_n else ""
    fallback_str = f"  [surya_fallback={fallback_n}]" if fallback_n else ""
    return (f"removed={removed_n:3d}  added={added_n:3d}  "
            f"total={len(merged):3d}{noise_str}{fallback_str}  {surya_path.name}")


def run(
    surya_dir:    Path,
    paddle_dir:   Path,
    output_dir:   Path,
    row_tolerance: int  = 10,
    min_bbox_area: int  = 200,
    skip_existing: bool = True,
    log_path:     Path | None = None,
) -> dict:
    """Merge Surya + Paddle files with the same name. -> {"success", "error", "skipped"}."""
    log = setup_logger("merger", log_path)
    print_step_banner(3, "MERGER – Paddle numbers into the Surya OCR")

    output_dir.mkdir(parents=True, exist_ok=True)
    surya_files = sorted(surya_dir.glob("*.json"))

    if not surya_files:
        log.warning("No JSON found in: %s", surya_dir)
        return {"success": 0, "error": 0, "skipped": 0}

    log.info("Files: %d  (row_tol=%dpx  min_area=%dpx²)",
             len(surya_files), row_tolerance, min_bbox_area)

    success = error = skipped = 0
    timer = Timer()

    for surya_path in surya_files:
        paddle_path = paddle_dir / surya_path.name
        out_path    = output_dir / surya_path.name

        if not paddle_path.exists():
            log.warning("SKIP %s – no matching Paddle file", surya_path.name)
            skipped += 1
            continue

        if skip_existing and out_path.exists():
            log.info("SKIP %s (already done)", surya_path.name)
            skipped += 1
            continue

        try:
            msg = _merge_single(surya_path, paddle_path, out_path, row_tolerance, min_bbox_area)
            log.info(msg)
            success += 1
        except Exception as exc:
            log.error("✖  %s  →  %s", surya_path.name, exc)
            error += 1

    print_summary(success, len(surya_files) - skipped, timer.elapsed_str())
    return {"success": success, "error": error, "skipped": skipped}
