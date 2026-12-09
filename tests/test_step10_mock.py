"""
test_step10_mock.py - step 10 against a fake LLM server (no quota, no network).
Simulates: a 429 on the first call, a server rejecting response_format/reasoning_effort (400),
JSON wrapped in a ```fence```, and one "invented" number to check the unverified_number flag.

Run:  python test_step10_mock.py
"""

import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from steps import step10_llm_cleanup as s10
from utils.llm_client import LLM
from tests.test_helpers import (QuietHandler, fmt_vn, geo_cell, grid_cells, ocr_item, reference_for,
                          start_server)

STATE = {"n": 0}


def fake_llm_answer(user_text):
    """An 'ideal' LLM for the ambiguous rows: align by line order, null when missing."""
    roles = json.loads(user_text.split("ROLES: ", 1)[1].split("\n", 1)[0])
    body = user_text.split("BODY_ROWS:\n", 1)[1]
    L = lambda c: c if isinstance(c, list) else ([c] if c else [])
    rows = []
    for line in body.splitlines():
        cells = json.loads(line)[1:]
        g = lambda i: L(cells[i]) if i is not None else []
        code, name, vals = g(roles["code"]), g(roles["name"]), [g(v) for v in roles["values"]]
        for k in range(max(len(code), len(name))):
            out = []
            for vl in vals:
                v = vl[k].strip() if k < len(vl) else ""
                if v in ("", "-"):
                    out.append(None)
                else:
                    out.append(("-" if v.startswith("(") else "") + re.sub(r"\D", "", v))
            rows.append([code[k] if k < len(code) else None, name[k] if k < len(name) else "", None, *out])
    return {"rows": rows}


class Handler(QuietHandler):
    def do_POST(self):
        payload = self.read_json()
        STATE["n"] += 1
        if STATE["n"] == 1:                        # 1) rate limit
            self.send_json({"error": "rate limited"}, 429, {"Retry-After": "0"}); return
        if "response_format" in payload or "reasoning_effort" in payload:   # 2) unsupported parameter
            self.send_json({"error": "unsupported parameter"}, 400); return
        ans = fake_llm_answer(payload["messages"][-1]["content"])
        for r in ans["rows"]:                      # 3) invent one number (code 150, first time only)
            if r[0] == "150" and not STATE.get("corrupted"):
                r[3] = "777777"; STATE["corrupted"] = True
        self.send_chat("```json\n" + json.dumps(ans, ensure_ascii=False) + "\n```")


def multi(vals):
    return "\n".join(fmt_vn(v) for v in vals)


def fixture():
    K = 1000
    H = ["TÀI SẢN", "Mã số", "Thuyết minh", "Số cuối kỳ", "Số đầu năm"]   # layout: name first, code second

    def r(name, code, end, beg=None, note=""):
        return [name, code, note, fmt_vn(end * K), fmt_vn((end if beg is None else beg) * K)]
    assets = [H,
              r("A - TÀI SẢN NGẮN HẠN", "100", 2150),
              ["Tiền và các khoản tương đương tiền\nTiền\nCác khoản tương đương tiền", "110\n111\n112",
               "V.1\n\n", multi([1500 * K, 1000 * K, 500 * K]), multi([1500 * K, 1000 * K, 500 * K])],   # merged, counts agree -> rules
              r("Đầu tư tài chính ngắn hạn", "120", 300),
              r("Các khoản phải thu ngắn hạn", "130", 200),
              ["Hàng tồn kho\nHàng tồn kho\nDự phòng giảm\ngiá hàng tồn kho", "140\n141\n149", "",
               multi([100 * K, 110 * K, -10 * K]), multi([100 * K, 110 * K, -10 * K])],             # wrapped name -> rules
              ["Tài sản ngắn hạn khác\nChi phí trả trước", "150\n151", "", fmt_vn(50 * K), fmt_vn(50 * K)],  # counts differ -> LLM
              r("B - TÀI SẢN DÀI HẠN", "200", 850),
              r("Tài sản cố định", "220", 800),
              r("Tài sản dài hạn khác", "260", 50),
              r("TỔNG CỘNG TÀI SẢN", "270", 3000)]
    equity = [["NGUỒN VỐN", "Mã số", "Thuyết minh", "Số cuối kỳ", "Số đầu năm"],
              r("C - NỢ PHẢI TRẢ", "300", 1500),
              r("Nợ ngắn hạn", "310", 1200),
              r("Nợ dài hạn", "330", 300),
              r("D - VỐN CHỦ SỞ HỮU", "400", 1500),
              r("Vốn chủ sở hữu", "410", 1500),
              r("TỔNG CỘNG NGUỒN VỐN", "440", 3000, 3100)]                                          # column 2 deliberately off
    income = [["Mã số", "CHỈ TIÊU", "Thuyết minh", "Quý này", "Quý trước"],
              ["01", "Doanh thu bán hàng", "VI.1", fmt_vn(1000 * K), fmt_vn(900 * K)],
              ["02", "Các khoản giảm trừ", "", fmt_vn(-100 * K), fmt_vn(-90 * K)],
              ["10", "Doanh thu thuần", "", fmt_vn(900 * K), fmt_vn(810 * K)]]
    return {"company_code": "TST", "report_code": "Q1", "year": "2025", "company_name": "TEST",
            "tables": [
                {"statement": "BẢNG CÂN ĐỐI KẾ TOÁN", "title": "TÀI SẢN", "cells": grid_cells(assets)},
                {"statement": "BẢNG CÂN ĐỐI KẾ TOÁN", "title": "NGUỒN VỐN", "cells": grid_cells(equity)},
                {"statement": "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH", "title": "KQKD", "cells": grid_cells(income)},
            ]}


def test_geometry():
    """Table with "items": codes whose y DRIFTS 7% down the page (+ a few exact ones), one wrapped name."""
    n, pitch = 14, 55
    codes = [str(100 + 10 * i) for i in range(n)]
    cells = [geo_cell(0, c, h, [ocr_item(h, c, 40)])
             for c, h in enumerate(["TÀI SẢN", "Mã số", "Thuyết minh", "Cuối kỳ", "Đầu năm"])]
    for i in range(n):
        y = 150 + pitch * i + (pitch if i > 5 else 0)          # the wrapped name takes one extra line
        name = f"{i + 1}. Chỉ tiêu số {i}"
        nm_items = [ocr_item(name, 0, y)]
        if i == 5:                                            # wrapped name (2nd line starts lowercase)
            nm_items.append(ocr_item("tiếp theo của tên", 0, y + 45))
        cy = y if i in (3, 11) else 1.07 * y - 38             # 2 codes with exact y, the rest drift
        v1, v2 = fmt_vn((i + 1) * 1_000_000), fmt_vn((i + 1) * 2_000_000)
        cells += [geo_cell(i + 1, 0, name, nm_items), geo_cell(i + 1, 1, codes[i], [ocr_item(codes[i], 1, cy)]),
                  geo_cell(i + 1, 2, "", []), geo_cell(i + 1, 3, v1, [ocr_item(v1, 3, y - 4)]),
                  geo_cell(i + 1, 4, v2, [ocr_item(v2, 4, y - 3)])]
    res = s10.rebuild_table(cells)
    got = [r["code"] for r in res["rows"]]
    assert got == codes, (got, codes)
    assert res["rows"][5]["name"].endswith("tiếp theo của tên"), res["rows"][5]
    assert [r["values"][0] for r in res["rows"]] == [(i + 1) * 1_000_000 for i in range(n)]
    assert res["columns"] == ["Cuối kỳ", "Đầu năm"], res["columns"]
    assert not res["orphans"], res["orphans"]


def test_code_clear():
    """A section heading carries code 33 of its child row "Tiền thu từ đi vay": the wrong code must be cleared
    and 33 given to the right row."""
    def row(code, name, v):
        return {"code": code, "name": name, "note": None, "values": [v], "src": "y"}
    rows = [row("30", "Lưu chuyển tiền thuần từ hoạt động đầu tư", 5),
            row("33", "III. LƯU CHUYỂN TIỀN TỪ HOẠT ĐỘNG TÀI CHÍNH", None),
            row(None, "1. Tiền thu từ đi vay", 2614),
            row("34", "2. Tiền trả nợ gốc vay", -5284),
            row("36", "3. Cổ tức, lợi nhuận đã trả cho chủ sở hữu", -9),
            row("40", "Lưu chuyển tiền thuần từ hoạt động tài chính", -2679)]
    stat = s10.repair_codes(rows, reference_for("CASH_FLOW"))
    assert rows[1]["code"] is None and "code_cleared" in rows[1]["flags"], rows[1]
    assert rows[2]["code"] == "33", rows[2]
    assert stat["cleared"] == 1, stat
    chk = s10.run_checks("CASH_FLOW", rows, ["k"])
    assert [c for c in chk if c["check"].startswith("40")][0]["status"] == "ok", chk


def main():
    url = start_server(Handler)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "in").mkdir()
        (tmp / "in" / "TST_Q1_2025.json").write_text(json.dumps(fixture(), ensure_ascii=False), encoding="utf-8")
        args = SimpleNamespace(only=None, max_tables=0, chunk_rows=25, reference=None, dump_prompts=False)
        llm = LLM(url, "mock", None, reasoning_effort="low", sleep=0, cache_dir=tmp / "out" / "_llm_cache")
        res = s10.run(tmp / "in", tmp / "out", llm, args)
        s10.print_summary(res)

        r = res["TST_Q1_2025.json"]
        bs = r["statements"]["BALANCE_SHEET"]
        row = {x["code"]: x for x in bs["rows"] if x["code"]}
        assert bs["columns"] == ["Số cuối kỳ", "Số đầu năm"], bs["columns"]
        assert all(c in row for c in ("111", "112", "141", "149", "150", "151")), list(row)
        assert row["112"]["src"] == "rule" and row["112"]["values"][0] == 500000, row["112"]
        assert row["149"]["name"] == "Dự phòng giảm giá hàng tồn kho", row["149"]
        assert row["149"]["values"] == [-10000] * 2, row["149"]
        assert row["150"]["src"] == "llm" and "unverified_number" in row["150"].get("flags", []), row["150"]
        assert row["151"]["values"] == [None, None], row["151"]      # the LLM must not shift values up
        assert bs["summary"]["rows_by_rule"] > bs["summary"]["rows_by_llm"] > 0, bs["summary"]
        # the invented number (150) and the off 440 column are caught by the identities and fixed, with a trace
        assert "value_fixed_by_identity" in row["150"]["flags"] and row["150"]["replaced_values"]["0"] == 777777, row["150"]
        assert "value_fixed_by_identity" in row["440"]["flags"] and row["440"]["replaced_values"]["1"] == 3100 * 1000, row["440"]
        assert all(c["status"] == "ok" for c in bs["checks"]), bs["checks"]
        assert any(w["issue"] == "unverified_number" for w in r["warnings"]), r["warnings"]
        inc = r["statements"]["INCOME_STATEMENT"]
        assert inc["summary"]["rows_by_llm"] == 0 and all(c["status"] == "ok" for c in inc["checks"]), inc
        assert {"response_format", "reasoning"} <= llm.drop
        # a number with CUT digits must be caught (a "contains" check used to miss it)
        w = []
        out = s10.normalize_rows([["110", "x", None, "1877791791", None]], 2, {"1877791791943"}, "t", w)
        assert out[0]["flags"] == ["unverified_number"], out
        # re-run -> fully cached
        STATE["n"] = 0
        llm2 = LLM(url, "mock", None, cache_dir=tmp / "out" / "_llm_cache")
        s10.run(tmp / "in", tmp / "out", llm2, args)
        assert llm2.n_calls == 0 and llm2.n_cached > 0
        test_geometry()
        test_code_clear()
        print("\nSTEP10: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
