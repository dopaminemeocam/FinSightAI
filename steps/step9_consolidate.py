"""
step9_consolidate.py - Step 9: merge every page of the SAME report (company + report type + year) into one
document: company name, report name and the tables (tables split across pages are joined). Outside text
is not included.

ALL tables are kept by default. Each table has a "statement" field:
  - "BẢNG CÂN ĐỐI KẾ TOÁN" / "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH" /
    "BÁO CÁO LƯU CHUYỂN TIỀN TỆ"  (the 3 core statements, listed first)
  - "THUYẾT MINH"  (notes: tables titled like "5. Tiền và...")
  - "KHÁC"         (anything that could not be classified)
--core-only keeps only the 3 core statements.

Output per report: <COMPANY>_<REPORT>_<YEAR>.md (human readable) and .json (used by step 10).

    py -3.10 steps/step9_consolidate.py --pipeline-output pipeline_output --out pipeline_output/09_consolidated_reports
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from utils.common import cells_to_grid, load_cells, load_json, row_cells, save_json

NOTES_LABEL = "THUYẾT MINH"
OTHER_LABEL = "KHÁC"
BALANCE_SHEET, INCOME_STATEMENT, CASH_FLOW = ("BẢNG CÂN ĐỐI KẾ TOÁN", "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH",
                                              "BÁO CÁO LƯU CHUYỂN TIỀN TỆ")
CORE_ORDER = (BALANCE_SHEET, INCOME_STATEMENT, CASH_FLOW)

CELLS_RE = re.compile(r"^([A-Za-z0-9]+)_([A-Za-z0-9]+)_(\d{4})_(\d+)_table_(\d+)$")
OUTSIDE_RE = re.compile(r"^([A-Za-z0-9]+)_([A-Za-z0-9]+)_(\d{4})_(\d+)_outside$")

# Vietnamese keywords matched against OCR text (lower-case)
REPORT_TITLE_HINTS = ("báo cáo", "bctc", "bang can doi", "bảng cân đối")
BOILERPLATE_HINTS = ("đính kèm", "bộ phận hợp thành", "thuyết minh này")
TERMINATOR_KEYWORDS = ("tổng", "cộng", "total")
STATEMENT_TITLE_HINTS = ("báo cáo tình hình tài chính", "báo cáo kết quả hoạt động",
                         "báo cáo lưu chuyển tiền tệ", "bảng cân đối kế toán",
                         "kết quả kinh doanh", "lưu chuyển tiền")
STATEMENT_HINTS = ((BALANCE_SHEET, ("tình hình tài chính", "cân đối kế toán")),
                   (INCOME_STATEMENT, ("kết quả hoạt động", "kết quả kinh doanh")),
                   (CASH_FLOW, ("lưu chuyển tiền",)))
NOTE_NUMBER_RE = re.compile(r"^\d+\.\d*\.?\s+\S")  # e.g. "5. Tiền và..." or "5.1 ..."

MAX_TITLE_LEN = 60
HEADER_SIMILARITY_THRESHOLD = 0.6


def _group_tables(cells_dir: Path):
    groups: dict[tuple, list] = {}
    for f in sorted(cells_dir.glob("*.json")):
        m = CELLS_RE.match(f.stem)
        if not m:
            continue
        company, report, year, page, table_idx = m.groups()
        cells = load_cells(f)
        if not cells:
            continue
        for c in cells:
            c["src"] = f.stem          # crop image stem (04_table_crops/<stem>.jpg) - used by step10_vision
        groups.setdefault((company, report, year), []).append((int(page), int(table_idx), cells))
    for key in groups:
        groups[key].sort(key=lambda x: (x[0], x[1]))
    return groups


def _group_outside_text(outside_dir: Path):
    groups: dict[tuple, list] = {}
    if not outside_dir.exists():
        return groups
    for f in sorted(outside_dir.glob("*.json")):
        m = OUTSIDE_RE.match(f.stem)
        if not m:
            continue
        company, report, year, page = m.groups()
        groups.setdefault((company, report, year), []).append((int(page), load_json(f).get("ocr", [])))
    for key in groups:
        groups[key].sort(key=lambda x: x[0])
    return groups


def _text(c: dict) -> str:
    return (c.get("text") or "").strip()


def _row_text(cells: list[dict], row_idx: int) -> list[str]:
    return [_text(c) for c in row_cells(cells, row_idx)]


def _n_cols(cells: list[dict]) -> int:
    return len(set(c["position"][1] for c in cells)) if cells else 0


def _n_rows(cells: list[dict]) -> int:
    return len(set(c["position"][0] for c in cells)) if cells else 0


def _row_similarity(row_a: list[str], row_b: list[str]) -> float:
    if len(row_a) != len(row_b):
        return 0.0
    pairs = [(a, b) for a, b in zip(row_a, row_b) if a or b]
    if not pairs:
        return 0.0
    return sum(SequenceMatcher(None, a, b).ratio() for a, b in pairs) / len(pairs)


def _same_header(prev_cells: list[dict], next_cells: list[dict]) -> bool:
    """True when the next table starts by repeating the previous table's header row."""
    next_row0 = _row_text(next_cells, 0)
    return _row_similarity(next_row0, _row_text(prev_cells, 0)) >= HEADER_SIMILARITY_THRESHOLD and any(next_row0)


def _looks_like_header(row_texts: list[str]) -> bool:
    non_empty = [t for t in row_texts if t]
    if len(non_empty) < 3:
        return False
    numeric_like = sum(1 for t in non_empty if re.fullmatch(r"[\d.,\-()]+", t))
    return numeric_like < len(non_empty) * 0.5


def _ends_with_terminator_row(cells: list[dict]) -> bool:
    if not cells:
        return False
    max_row = max(c["position"][0] for c in cells)
    last_row_text = " ".join(_row_text(cells, max_row)).lower()
    return any(kw in last_row_text for kw in TERMINATOR_KEYWORDS)


def _is_continuation(prev_cells: list[dict], next_cells: list[dict]) -> bool:
    if not prev_cells or not next_cells:
        return False
    if _ends_with_terminator_row(prev_cells) or _n_cols(prev_cells) != _n_cols(next_cells):
        return False
    return _same_header(prev_cells, next_cells) or not _looks_like_header(_row_text(next_cells, 0))


def _text_set(cells: list[dict]) -> set[str]:
    texts = (re.sub(r"\s+", " ", c.get("text", "")).strip() for c in cells)
    return {t for t in texts if len(t) >= 2}


def _dedupe_tables(tables: list[tuple], min_cells: int = 8, thr: float = 0.9) -> tuple[list[tuple], int]:
    """Drop DUPLICATE tables (e.g. the same page fed twice): if >= thr of the smaller table's text cells are in
    the other table, drop the smaller one (equal size -> drop the later one)."""
    sets = [_text_set(t[2]) for t in tables]
    drop: set[int] = set()
    for i in range(len(tables)):
        for j in range(i + 1, len(tables)):
            if i in drop or j in drop:
                continue
            a, b = sets[i], sets[j]
            if min(len(a), len(b)) < min_cells:
                continue
            if len(a & b) / min(len(a), len(b)) >= thr:
                drop.add(i if len(a) < len(b) else j)
    return [t for k, t in enumerate(tables) if k not in drop], len(drop)


def _max_y(cells: list[dict]) -> float:
    ys = []
    for c in cells:
        if c.get("bbox"):
            ys.append(c["bbox"][3])
        for it in c.get("items") or []:
            ys.append(it["bbox"][3])
    return max(ys) if ys else 0


def _shift_y(cell: dict, dy: float) -> dict:
    """Move the cell and its OCR lines (items) down by dy px."""
    if cell.get("bbox"):
        b = list(cell["bbox"])
        cell["bbox"] = [b[0], b[1] + dy, b[2], b[3] + dy]
    if cell.get("items"):
        cell["items"] = [{**it, "bbox": [it["bbox"][0], it["bbox"][1] + dy,
                                         it["bbox"][2], it["bbox"][3] + dy]} for it in cell["items"]]
    return cell


def _merge_two_tables(prev_cells: list[dict], next_cells: list[dict]) -> list[dict]:
    start_row = 1 if _same_header(prev_cells, next_cells) else 0
    row_offset = max(c["position"][0] for c in prev_cells) + 1 - start_row
    # each page has its own y coordinates (starting near 0): stack the next page BELOW the previous one
    # so step 10's y-based row rebuild does not mix pages
    y_offset = _max_y(prev_cells)
    merged = [dict(c) for c in prev_cells]
    for c in next_cells:
        r = c["position"][0]
        if r < start_row:
            continue
        c2 = dict(c)
        c2["position"] = [r + row_offset, c["position"][1], c["position"][2], c["position"][3]]
        merged.append(_shift_y(c2, y_offset))
    return merged


def _merge_table_sequence(tables: list[tuple], page_statement: dict[int, str] | None = None) -> list[tuple]:
    """
    tables: [(page, table_idx, cells), ...] sorted, fake tables already removed.
    page_statement: {page: statement} ONLY for pages with a clear statement title. Two consecutive pages that
      both have a title of a DIFFERENT statement are never joined, even if their column headers match.
    Returns [(first_page, cells), ...]: one logical table per element with its FIRST page (used for its title).
    """
    if not tables:
        return []
    page_statement = page_statement or {}
    logical_tables: list[list] = [[tables[0][0], tables[0][2]]]  # [first_page, cells]
    last_page = tables[0][0]
    for page, _table_idx, cells in tables[1:]:
        is_first_table_of_page = page != last_page
        is_next_page = page == last_page + 1
        s_prev, s_next = page_statement.get(last_page), page_statement.get(page)
        different_statement = bool(s_prev and s_next and s_prev != s_next)
        if (is_next_page and is_first_table_of_page and not different_statement
                and _is_continuation(logical_tables[-1][1], cells)):
            logical_tables[-1][1] = _merge_two_tables(logical_tables[-1][1], cells)
        else:
            logical_tables.append([page, cells])
        last_page = page
    return [(fp, cells) for fp, cells in logical_tables]


def _is_probably_title_table(cells: list[dict]) -> bool:
    if not cells or len(cells) > 12:
        return False
    return sum(1 for c in cells if _text(c)) <= 1


def _classify_statement(title: str) -> str | None:
    """Which core statement a table belongs to, from its title. None for notes, appendices..."""
    low = (title or "").lower()
    for statement, hints in STATEMENT_HINTS:
        if any(h in low for h in hints):
            return statement
    return None


def _guess_table_title(page: int, outside_by_page: dict[int, list],
                       fake_title_texts_by_page: dict[int, list[str]], fallback: str) -> str:
    """
    Guess a table's own title from the outside text at the TOP of the page where it starts. Priority:
    (1) a standard statement name ("BÁO CÁO TÌNH HÌNH TÀI CHÍNH"...), (2) a numbered note title
    ("5. Tiền và các khoản tương đương tiền"). Otherwise `fallback` (the report name).
    The real statement title is sometimes detected by YOLO as a "fake table" (like the letterhead),
    so the texts of those fake tables on the same page are searched too.
    """
    items = outside_by_page.get(page, [])
    items_sorted = sorted(items, key=lambda it: it.get("bbox", [0, 0, 0, 0])[1]) if items else []
    fakes = fake_title_texts_by_page.get(page, [])
    candidates = [
        ([it.get("text", "").strip() for it in items_sorted[:6]], lambda t: any(h in t.lower() for h in STATEMENT_TITLE_HINTS)),
        (fakes, lambda t: any(h in t.lower() for h in STATEMENT_TITLE_HINTS)),
        ([it.get("text", "").strip() for it in items_sorted[:10]], NOTE_NUMBER_RE.match),
        (fakes, NOTE_NUMBER_RE.match),
    ]
    for texts, ok in candidates:
        for t in texts:
            if len(t) <= 80 and ok(t):
                return t
    return fallback


def _guess_company_and_report_name(outside_pages: list, tables: list, company_code: str,
                                   report_code: str, year: str) -> tuple[str, str]:
    company_name = company_code
    report_name = f"{report_code} {year}"

    top_lines = []
    for _page, items in outside_pages:
        if not items:
            continue
        page_width = max((it.get("bbox", [0, 0, 0, 0])[2] for it in items), default=0)
        left_items = [it for it in items if it.get("bbox", [0, 0, 0, 0])[0] < page_width * 0.5]
        top_item = min(left_items or items, key=lambda it: it.get("bbox", [0, 0, 0, 0])[1])
        text = top_item.get("text", "").strip()
        if text:
            top_lines.append(text)
    if top_lines:
        company_name = Counter(top_lines).most_common(1)[0][0]

    for _page, items in outside_pages:
        for it in items:
            t = it.get("text", "").strip()
            low = t.lower()
            if len(t) > MAX_TITLE_LEN or any(b in low for b in BOILERPLATE_HINTS):
                continue
            if any(h in low for h in REPORT_TITLE_HINTS) and len(t) > 8:
                return company_name, t

    for cells in tables:
        if _n_rows(cells) <= 1:
            non_empty = [_text(c) for c in cells if _text(c)]
            if len(non_empty) == 1 and len(non_empty[0]) <= MAX_TITLE_LEN \
                    and any(h in non_empty[0].lower() for h in REPORT_TITLE_HINTS):
                return company_name, non_empty[0]

    return company_name, report_name


def _cells_to_markdown(cells: list[dict]) -> str:
    if not cells:
        return "*(empty table)*"
    grid = cells_to_grid(cells, text=lambda c: (c.get("text") or "").replace("\n", " ").replace("|", "\\|").strip())
    n_rows, n_cols = len(grid), len(grid[0])
    # right-align columns that are mostly numbers (amounts / percentages), left-align text columns
    aligns = []
    for col in range(n_cols):
        col_vals = [grid[r][col] for r in range(1, n_rows) if grid[r][col]]
        if not col_vals:
            aligns.append(":---")
            continue
        numeric_like = sum(1 for v in col_vals if re.fullmatch(r"[\d.,\-()%]+", v))
        aligns.append("---:" if numeric_like >= len(col_vals) * 0.6 else ":---")
    lines = ["| " + " | ".join(grid[0]) + " |", "| " + " | ".join(aligns) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in grid[1:]]
    return "\n".join(lines)


def _classify_tables(titled_tables, first_pages, page_statement, report_name):
    """Core statement of every logical table (None = not a core statement)."""
    # A table with its own title is classified by that title. A table WITHOUT its own title (it carries the
    # report name as fallback) is classified only by the statement title on the SAME page; otherwise None
    # (inferred from neighbours below, or it ends up in KHÁC). This avoids putting every untitled table
    # into the first statement.
    classes = [page_statement.get(fp) if title == report_name else _classify_statement(title)
               for (title, _cells), fp in zip(titled_tables, first_pages)]
    # Unclassified table (its title was often lost in a fake table): if the table right before/after IS
    # classified and has the SAME number of columns, it is most likely the same statement
    # (e.g. TÀI SẢN + NGUỒN VỐN both belong to the balance sheet and share the column layout).
    n = len(titled_tables)
    for i in range(n):
        if classes[i] is not None:
            continue
        # a numbered note title ("5. Tiền và...") is a real note table: never attach it to a neighbour
        if NOTE_NUMBER_RE.match(titled_tables[i][0] or ""):
            continue
        cols_i = _n_cols(titled_tables[i][1])
        if i > 0 and classes[i - 1] is not None and _n_cols(titled_tables[i - 1][1]) == cols_i:
            classes[i] = classes[i - 1]
        elif i < n - 1 and classes[i + 1] is not None and _n_cols(titled_tables[i + 1][1]) == cols_i:
            classes[i] = classes[i + 1]
    return classes


def _write_report(out_dir: Path, base_name: str, company_code, report_code, year, company_name,
                  ordered_statements, by_statement):
    parts = [f"# {company_name}", ""]
    n = 0
    for stmt_name in ordered_statements:
        parts += [f"# {stmt_name}", ""]
        for title, cells in by_statement[stmt_name]:
            n += 1
            parts += [f"## {n}. {title}", "", _cells_to_markdown(cells), "", "---", ""]
    (out_dir / f"{base_name}.md").write_text("\n".join(parts), encoding="utf-8")
    save_json({
        "company_code": company_code, "report_code": report_code, "year": year,
        "company_name": company_name,
        "tables": [{"statement": stmt_name, "title": title, "cells": cells}
                   for stmt_name in ordered_statements for title, cells in by_statement[stmt_name]],
    }, out_dir / f"{base_name}.json")


def run(pipeline_output_dir: Path, out_dir: Path, core_only: bool = False) -> dict:
    cells_dir = pipeline_output_dir / "06_matched_cells"
    outside_dir = pipeline_output_dir / "08_outside_text"
    out_dir.mkdir(parents=True, exist_ok=True)

    table_groups = _group_tables(cells_dir)
    outside_groups = _group_outside_text(outside_dir)

    n_written = 0
    for key, tables in table_groups.items():
        company_code, report_code, year = key
        outside_pages_list = outside_groups.get(key, [])
        company_name, report_name = _guess_company_and_report_name(
            outside_pages_list, [t[2] for t in tables], company_code, report_code, year)
        outside_by_page = {p: items for p, items in outside_pages_list}

        real_tables = [t for t in tables if not _is_probably_title_table(t[2])]
        fake_title_texts_by_page: dict[int, list[str]] = {}
        for page, _table_idx, cells in tables:
            if _is_probably_title_table(cells):
                texts = [_text(c) for c in cells if _text(c)]
                if texts:
                    fake_title_texts_by_page.setdefault(page, []).extend(texts)

        page_statement: dict[int, str] = {}
        for pg in {t[0] for t in tables}:
            evidence = [it.get("text", "") for it in outside_by_page.get(pg, [])[:12]]
            evidence += fake_title_texts_by_page.get(pg, [])
            for txt in evidence:
                st = _classify_statement(txt) if len(txt) <= 80 else None
                if st:
                    page_statement[pg] = st
                    break

        real_tables, n_dup = _dedupe_tables(real_tables)
        if n_dup:
            print(f"  [{company_code}_{report_code}_{year}] dropped {n_dup} duplicate table(s)")
        logical_tables = _merge_table_sequence(real_tables, page_statement)

        titled_tables = [(_guess_table_title(fp, outside_by_page, fake_title_texts_by_page, fallback=report_name),
                          cells) for fp, cells in logical_tables]
        first_pages = [fp for fp, _ in logical_tables]
        classes = _classify_tables(titled_tables, first_pages, page_statement, report_name)

        by_statement: dict[str, list[tuple[str, list[dict]]]] = {}
        for (title, cells), stmt in zip(titled_tables, classes):
            if stmt is None:
                if core_only:
                    continue
                stmt = NOTES_LABEL if NOTE_NUMBER_RE.match(title or "") else OTHER_LABEL
                if title == report_name:
                    title = "(untitled table)"
            by_statement.setdefault(stmt, []).append((title, cells))

        # ONE file per report; fixed statement order (balance sheet -> income -> cash flow -> notes -> other),
        # reading order inside each statement
        ordered_statements = [s for s in CORE_ORDER + (NOTES_LABEL, OTHER_LABEL) if s in by_statement]
        if not ordered_statements:
            continue
        _write_report(out_dir, f"{company_code}_{report_code}_{year}", company_code, report_code, year,
                      company_name, ordered_statements, by_statement)
        n_written += 1

    return {"n_files": n_written, "n_source_groups": len(table_groups)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline-output", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--core-only", action="store_true",
                    help="keep only the 3 core statements (balance sheet / income / cash flow)")
    args = ap.parse_args()
    result = run(args.pipeline_output, args.out, core_only=args.core_only)
    scope = "the 3 core statements" if args.core_only else "ALL tables"
    print(f"Wrote {result['n_files']} report(s) (one .md + one .json each, with {scope}) "
          f"from {result['n_source_groups']} source group(s).")
