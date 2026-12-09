"""
steps/step7_markdown.py
────────────────────────
STEP 7: per-page Markdown
  - reads the table cells and the outside text produced by step 6
  - lays out the outside text (left / right from the bbox)
  - writes one .md per source page (step 8 later builds the final, correctly ordered report)
"""

from pathlib import Path
from PIL import Image

from utils.common import (
    cells_to_grid, find_image, load_json, Timer,
    print_step_banner, print_summary, setup_logger,
)

MAX_COLUMNS_FOR_MARKDOWN = 20  # wider tables get a warning
ROW_GAP = 25                   # px: boxes whose y differs by <= ROW_GAP are on the same line
THRESHOLD = 0.20               # box centre > (1 + THRESHOLD) * page centre -> right, otherwise left
LINE_WIDTH = 104               # characters in a full line
DEFAULT_PAGE_WIDTH = 2480      # A4 at 300 dpi


def _md_cell_text(cell: dict) -> str:
    """Full cell text on one line (long text is kept, not cut with "...")."""
    text = " ".join((cell.get("text") or "").split())
    return text.replace("|", "\\|")


def _cells_to_markdown(cells: list[dict], skip_empty_rows: bool = True) -> str:
    """Cells (position = row, col, rowspan, colspan) -> Markdown table."""
    if not cells:
        return ""
    grid = cells_to_grid(cells, text=_md_cell_text, include_rowspan=True)
    n_cols = len(grid[0])
    warning = ""
    if n_cols > MAX_COLUMNS_FOR_MARKDOWN:
        warning = f"> **⚠️ Warning:** the table has {n_cols} columns and may not render well in Markdown.\n\n"
    lines = ["| " + " | ".join(grid[0]) + " |",
             "|" + "|".join(" :--- " for _ in range(n_cols)) + "|"]
    for row in grid[1:]:
        if skip_empty_rows and all(cell == "" for cell in row):
            continue
        lines.append("| " + " | ".join(row) + " |")
    return warning + "\n".join(lines)


def _classify_alignment(bbox: list, page_center: float) -> str:
    """'right' when the box centre is clearly right of the page centre, otherwise 'left'."""
    x1, _, x2, _ = bbox
    return "right" if (x1 + x2) / 2 / page_center > 1 + THRESHOLD else "left"


def _group_rows(items: list) -> list:
    """Group text items into lines by y."""
    rows = []
    for item in sorted(items, key=lambda x: x["y"]):
        if rows and abs(item["y"] - rows[-1][0]["y"]) <= ROW_GAP:
            rows[-1].append(item)
        else:
            rows.append([item])
    return rows


def _row_to_text(row: list) -> str:
    """One line of text with left / right alignment."""
    left = " ".join(i["text"] for i in row if i["align"] == "left")
    right = " ".join(i["text"] for i in row if i["align"] == "right")
    if left and right:
        return left + " " * max(1, LINE_WIDTH - len(left) - len(right)) + right
    if right:
        return " " * max(0, LINE_WIDTH - len(right)) + right
    return left


def _format_outside_text(outside_items: list[dict], page_width: int) -> str:
    """Outside text laid out left / right according to its bbox."""
    page_center = page_width / 2
    items = []
    for item in outside_items or []:
        bbox = item.get("bbox", [0, 0, 0, 0])
        text = (item.get("text") or "").strip()
        if not text or len(bbox) != 4:
            continue
        items.append({"text": text, "align": _classify_alignment(bbox, page_center), "y": (bbox[1] + bbox[3]) / 2})
    return "\n".join(line for line in map(_row_to_text, _group_rows(items)) if line)


def _get_page_width(image_path: Path) -> int:
    try:
        with Image.open(image_path) as img:
            return img.width
    except Exception:
        return DEFAULT_PAGE_WIDTH


def _get_table_bbox_from_cells(cells: list[dict]) -> tuple[int, int]:
    """(y_min, y_max) of a table, used to place it in the text flow."""
    if not cells:
        return (0, 0)
    y_min = min(cell.get("bbox", [0, 0, 0, 0])[1] for cell in cells)
    y_max = max(cell.get("bbox", [0, 0, 0, 0])[3] for cell in cells)
    return (y_min, y_max)


def _page_markdown(cf_list: list[Path], outside_items: list[dict], page_width: int, skip_empty_rows: bool) -> str:
    tables = []
    for cf in cf_list:
        cells = load_json(cf).get("cells", [])
        if cells:
            markdown = _cells_to_markdown(cells, skip_empty_rows)
            if markdown:
                tables.append((_get_table_bbox_from_cells(cells)[0], cf.name, markdown))
    tables.sort(key=lambda t: t[0])
    md_parts = []
    formatted_outside = _format_outside_text(outside_items, page_width)
    if formatted_outside:                          # outside text first, then the tables
        md_parts += ["# REPORT CONTENT\n", formatted_outside, ""]
    for _y, name, markdown in tables:
        md_parts += [f"## Table: {name}", markdown, ""]
    return "\n".join(md_parts).strip()


def run(
    cells_dir:      Path,
    output_dir:     Path,
    outside_dir:    Path | None = None,
    images_dir:     Path | None = None,
    skip_empty_rows: bool = True,
    skip_existing:  bool = True,
    log_path:       Path | None = None,
) -> dict:
    """Cells JSON + outside text JSON -> one .md per source page."""
    log = setup_logger("markdown", log_path)
    print_step_banner(7, "MARKDOWN – per-page report (tables + laid-out outside text)")

    output_dir.mkdir(parents=True, exist_ok=True)
    cell_files = sorted(cells_dir.glob("*.json"))
    if not cell_files:
        log.warning("No cells JSON found in: %s", cells_dir)
        return {"success": 0, "error": 0, "skipped": 0}

    grouped_cells: dict[str, list[Path]] = {}
    for cf in cell_files:
        stem = cf.stem
        if "_no_tables" in stem:
            continue
        source = stem[:stem.rfind("_table_")] if "_table_" in stem else stem
        grouped_cells.setdefault(source, []).append(cf)

    grouped_outside: dict[str, Path] = {}
    if outside_dir and outside_dir.exists():
        for of in outside_dir.glob("*_outside.json"):
            grouped_outside[of.stem.replace("_outside", "")] = of

    log.info("Source pages to process: %d", len(grouped_cells))
    success = error = skipped = 0
    timer = Timer()

    for source_stem, cf_list in grouped_cells.items():
        out_path = output_dir / (source_stem + ".md")
        if skip_existing and out_path.exists():
            log.info("SKIP  %s (exists)", source_stem)
            skipped += len(cf_list)
            continue

        log.info("PROCESS %s (%d tables)", source_stem, len(cf_list))
        try:
            page_width = DEFAULT_PAGE_WIDTH
            img_path = find_image(images_dir, source_stem)
            if img_path:
                page_width = _get_page_width(img_path)
                log.info("  📐 Page width: %d px", page_width)

            outside_items = []
            if source_stem in grouped_outside:
                outside_items = load_json(grouped_outside[source_stem]).get("ocr", [])
                log.info("  📝 Outside items: %d", len(outside_items))

            full_md = _page_markdown(cf_list, outside_items, page_width, skip_empty_rows)
            if full_md:
                out_path.write_text(full_md, encoding="utf-8")
                log.info("  ✅ Saved: %s (%d KB)", out_path.name, len(full_md) // 1024)
                success += 1
            else:
                log.warning("  ⚠️ Nothing to write for %s", source_stem)
                error += 1
        except Exception as exc:
            log.error("  ❌ %s → %s", source_stem, exc)
            error += 1

    print_summary(success, len(grouped_cells), timer.elapsed_str())
    return {"success": success, "error": error, "skipped": skipped}
