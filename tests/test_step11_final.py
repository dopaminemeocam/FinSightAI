"""test_step11_final.py - clean tables in the complete report: replaced tables, multi-page tables, dropped duplicates, kept notes."""

import json
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from steps import step11_final as s11


def cells(*rows, src=None):
    out = []
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            d = {"position": [r, c, 1, 1], "text": t, "bbox": [c * 100, r * 40, c * 100 + 100, r * 40 + 40]}
            if src:
                d["src"] = src
            out.append(d)
    return out


def main():
    po = Path(tempfile.mkdtemp())
    for d in ("06_matched_cells", "08_outside_text", "04_yolo_detect", "09_consolidated_reports", "10_x"):
        (po / d).mkdir()
    w = lambda p, o: (po / p).write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8")
    # page 1: main table (first half) + a DUPLICATE table (gone after step 9); page 2: second half of the main table + a notes table
    t1, t1dup, t2, t2note = ("ABC_Q1_2025_1_table_00", "ABC_Q1_2025_1_table_01", "ABC_Q1_2025_2_table_00", "ABC_Q1_2025_2_table_01")
    w(f"06_matched_cells/{t1}.json", {"cells": cells(["RAW1", "x"], ["RAW1b", "y"])})
    w(f"06_matched_cells/{t1dup}.json", {"cells": cells(["TRUNG", "x"], ["TRUNG2", "y"])})
    w(f"06_matched_cells/{t2}.json", {"cells": cells(["RAW2", "x"], ["RAW2b", "y"])})
    w(f"06_matched_cells/{t2note}.json", {"cells": cells(["THUYET_MINH", "5"], ["Tiền mặt", "100"])})
    for pg, y in (("ABC_Q1_2025_1", [300, 900]), ("ABC_Q1_2025_2", [300, 900])):
        w(f"04_yolo_detect/{pg}.json", {"tables": [{"bbox": [0, 400, 500, 800]}, {"bbox": [0, 1000, 500, 1300]}]})
    w("08_outside_text/ABC_Q1_2025_1_outside.json", {"ocr": [{"text": "TIEU DE", "bbox": [0, 100, 300, 140]}]})
    w("08_outside_text/ABC_Q1_2025_2_outside.json", {"ocr": [{"text": "CHU KY", "bbox": [0, 1500, 300, 1540]}]})
    # step 9: kept tables = main table (2 sources) + notes table; the duplicate was dropped
    w("09_consolidated_reports/ABC_Q1_2025.json", {"tables": [
        {"statement": "BẢNG CÂN ĐỐI KẾ TOÁN", "title": "T", "cells": cells(["a"], ["b"], src=t1) + cells(["c"], ["d"], src=t2)},
        {"statement": "THUYẾT MINH", "title": "5. Tiền", "cells": cells(["a"], ["b"], src=t2note)}]})
    rows = [{"code": "100", "name": "Tài sản", "note": None, "values": [1234567, -1234], "src": "y"},
            {"code": "110", "name": "Tiền", "note": "V.1", "values": [-1234, None], "src": "y", "flags": ["value_fixed_by_identity"]}]
    clean = {"statements": {"BALANCE_SHEET": {
        "statement_name": "BẢNG CÂN ĐỐI KẾ TOÁN", "columns": ["Cuối kỳ", "Đầu năm"], "rows": rows,
        "table_rows": [{"title": "T", "sources": [t1, t2], "start": 0, "end": 2}],
        "checks": [{"status": "mismatch", "column": "Cuối kỳ", "check": "270 = 100 + 200", "expected": 5, "computed": 7},
                   {"status": "ok", "column": "Cuối kỳ", "check": "x", "expected": 1, "computed": 1}]}}}
    w("10_x/ABC_Q1_2025_clean.json", clean)

    st = s11.build(po, po / "10_x", po / "out")
    md = (po / "out" / "ABC_Q1_2025.md").read_text(encoding="utf-8")
    assert md.count("clean table from step 10") == 1 and "| 100 | Tài sản |" in md, md
    assert "1.234.567" in md and "(1.234)" in md, md                       # Vietnamese number format, negatives in parentheses
    assert "Tiền †" in md and "corrected automatically" in md, md          # auto-fixed rows carry †
    assert "RAW1" not in md and "RAW2" not in md, "the main table must be replaced by the clean table"
    assert "merged" in md, "the second half of a multi-page table only leaves a note"
    assert "TRUNG" not in md, "the duplicate table (gone after step 9) must be dropped"
    assert "THUYET_MINH" in md, "the notes table is kept"
    assert md.index("TIEU DE") < md.index("clean table from step 10") < md.index("CHU KY"), md
    assert "0/" not in md and "1/2 identities hold" in md and "MISMATCH [Cuối kỳ] 270 = 100 + 200: printed 5, computed 7" in md, md[-500:]
    assert st["replaced_tables"] == 1 and st["continued_tables"] == 1 and st["dropped_tables"] == 1, st
    print("STEP11: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
