"""
test_main_flow.py - main.py chains steps 1 -> 9 and step 10 is a TOGGLE (no GPU / real models needed).
The heavy steps (1-5) are stubbed; fake steps 6/7 write sample data; steps 8, 9 and 10 run FOR REAL.
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

os.environ.pop("GROQ_API_KEY", None)          # no key -> step 8 must run without the LLM
os.environ.pop("FLAGS_use_mkldnn", None)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

import main as M
from tests.test_helpers import fmt_vn, geo_cell, ocr_item

assert os.environ.get("FLAGS_use_mkldnn") != "0", "main.py must not disable oneDNN by default (crashes Paddle)"

CALLS = []


def make_cells():
    """A table with 'items' (coordinates of every OCR line) and 'src', like real step 6/9 data."""
    cells = [geo_cell(0, c, h, [ocr_item(h, c, 40)])
             for c, h in enumerate(["TÀI SẢN", "Mã số", "Thuyết minh", "Số cuối kỳ", "Số đầu năm"])]
    for i in range(12):
        y = 150 + 55 * i
        name, code = f"{i + 1}. Chỉ tiêu số {i}", str(100 + 10 * i)
        v1, v2 = fmt_vn((i + 1) * 1_000_000), fmt_vn((i + 1) * 2_000_000)
        cells += [geo_cell(i + 1, 0, name, [ocr_item(name, 0, y)]), geo_cell(i + 1, 1, code, [ocr_item(code, 1, y)]),
                  geo_cell(i + 1, 2, "", []), geo_cell(i + 1, 3, v1, [ocr_item(v1, 3, y - 4)]),
                  geo_cell(i + 1, 4, v2, [ocr_item(v2, 4, y - 3)])]
    return cells


def install_stubs(out_base: Path):
    def rec(name):
        def fake(**kw):
            CALLS.append(name)
            return {"success": 1, "error": 0, "skipped": 0}
        return fake
    M.step1_surya_ocr.run = rec(1)
    M.step2_paddle_numbers.run = rec(2)
    M.step3_merger.run = rec(3)
    M.step5_table_structure.run = rec(5)

    def step4(**kw):
        CALLS.append(4)
        d = kw["output_dir"]; d.mkdir(parents=True, exist_ok=True)
        json.dump({"tables": [{"bbox": [50, 1000, 700, 1400], "conf": 0.9, "crop": "x"}]},
                  open(d / "ABC_Q1_2025_1.json", "w"))
        return {"success": 1, "error": 0, "skipped": 0}

    def step6(**kw):
        CALLS.append(6)
        c, o = kw["output_cells_dir"], kw["output_outside_dir"]
        c.mkdir(parents=True, exist_ok=True); o.mkdir(parents=True, exist_ok=True)
        cells = make_cells()
        for x in cells:
            x["src"] = "ABC_Q1_2025_1_table_00"
        json.dump({"cells": cells}, open(c / "ABC_Q1_2025_1_table_00.json", "w", encoding="utf-8"), ensure_ascii=False)
        json.dump({"ocr": [{"text": "CÔNG TY ABC", "bbox": [100, 100, 600, 140]},
                           {"text": "BẢNG CÂN ĐỐI KẾ TOÁN", "bbox": [100, 200, 600, 240]},
                           {"text": "Người lập biểu", "bbox": [100, 1700, 600, 1740]}]},
                  open(o / "ABC_Q1_2025_1_outside.json", "w", encoding="utf-8"), ensure_ascii=False)
        return {"success": 1, "error": 0, "skipped": 0}

    def step7(**kw):
        CALLS.append(7)
        kw["output_dir"].mkdir(parents=True, exist_ok=True)
        return {"success": 1, "error": 0, "skipped": 0}
    M.step4_yolo_detect.run = step4
    M.step6_match.run = step6
    M.step7_markdown.run = step7


def main():
    tmp = Path(tempfile.mkdtemp())
    inp, out = tmp / "in", tmp / "out"
    inp.mkdir()
    (inp / "ABC_Q1_2025_1.png").write_bytes(b"x")
    install_stubs(out)

    # 1) default: steps 1..9 run, step 10 does NOT
    CALLS.clear()
    res = M.main(["--input", str(inp), "--output", str(out)])
    assert CALLS == [1, 2, 3, 4, 5, 6, 7], CALLS
    assert sorted(res) == [1, 2, 3, 4, 5, 6, 7, 8, 9], sorted(res)
    assert 10 not in res and not list(out.glob("10_*")), "step 10 must be OFF by default"
    final = (out / "final_reports" / "ABC_Q1_2025.md").read_text(encoding="utf-8")
    assert final.index("CÔNG TY ABC") < final.index("<!-- table") < final.index("Người lập biểu"), final   # reading order
    assert res[8]["final_source"] == "original", res[8]                    # no API key -> no LLM
    rep = json.loads((out / "09_consolidated_reports" / "ABC_Q1_2025.json").read_text(encoding="utf-8"))
    assert rep["tables"] and rep["tables"][0]["statement"] == "BẢNG CÂN ĐỐI KẾ TOÁN", rep["tables"][0]["statement"]
    meta = json.loads((out / "pipeline_meta_report.json").read_text(encoding="utf-8"))
    assert meta["statistics"]["final_reports"] == ["ABC_Q1_2025.md"], meta["statistics"]
    assert "8" in meta["step_results"] and "9" in meta["step_results"]

    # 2) --step10 enables step 10 (y-coordinate mode, no API)
    CALLS.clear()
    res = M.main(["--input", str(inp), "--output", str(out), "--from-step", "8", "--step10"])
    assert CALLS == [], "--from-step 8 must not re-run steps 1..7"
    assert sorted(res) == [8, 9, 10] and res[10]["success"] == 1, res
    clean = json.loads((out / "10_llm_clean" / "ABC_Q1_2025_clean.json").read_text(encoding="utf-8"))
    bs = clean["statements"]["BALANCE_SHEET"]
    assert [r["code"] for r in bs["rows"]][:3] == ["100", "110", "120"] and bs["rows"][0]["src"] == "y", bs["rows"][:2]

    fc = (out / "final_reports_clean" / "ABC_Q1_2025.md").read_text(encoding="utf-8")
    assert "clean table from step 10" in fc and "| 100 |" in fc and "1.000.000" in fc, fc[:600]     # clean table, dotted numbers
    assert fc.index("CÔNG TY ABC") < fc.index("clean table from step 10") < fc.index("Người lập biểu")
    assert "Appendix: accounting identity checks" in fc
    assert "final_reports_clean" not in str(list((out / "final_reports").glob("*"))), "the OCR version must stay"

    # 3) --steps 10 alone also works
    res = M.main(["--input", str(inp), "--output", str(out), "--steps", "10"])
    assert sorted(res) == [10], res

    # 3b) --ocr surya: steps 2-3 are skipped and step 6 reads the Surya OCR folder
    CALLS.clear()
    seen = {}
    real6 = M.step6_match.run
    def spy6(**kw):
        seen["ocr_dir"] = kw["merged_ocr_dir"]
        return real6(**kw)
    M.step6_match.run = spy6
    res = M.main(["--input", str(inp), "--output", str(out), "--ocr", "surya", "--no-skip"])
    assert CALLS == [1, 4, 5, 6, 7], CALLS
    assert 2 not in res and 3 not in res, sorted(res)
    assert seen["ocr_dir"].name == "01_surya_ocr", seen
    meta = json.loads((out / "pipeline_meta_report.json").read_text(encoding="utf-8"))
    assert meta["pipeline_info"]["ocr_mode"] == "surya"
    CALLS.clear()
    M.main(["--input", str(inp), "--output", str(out), "--steps", "6", "--no-skip"])   # default stays hybrid
    assert seen["ocr_dir"].name == "03_merged_ocr", seen
    M.step6_match.run = real6

    # 4) --no-llm
    res = M.main(["--input", str(inp), "--output", str(out), "--steps", "8", "--no-llm"])
    assert res[8]["final_source"] == "original"
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nMAIN FLOW: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
