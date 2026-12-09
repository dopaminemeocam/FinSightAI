"""
test_step8_mock.py - step 8 with a fake LLM (no network / API key / heavy model).
Checks: LLM text fixes are accepted; changed digits / dropped ids / over-edits / network errors are rejected;
table numbers stay identical; TEDS vs GT goes up; the merged markdown follows y order and page order.

Run:  python test_step8_mock.py
"""

import json
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from steps import step8_postprocess as s8
from utils.llm_client import LLMError

FIX = {"Tai san ngan han": "Tài sản ngắn hạn", "Tien va cac khoan": "Tiền và các khoản",
       "CONG TY CO PHAN FPT": "CÔNG TY CỔ PHẦN FPT", "Ngay 31 thang 12": "Ngày 31 tháng 12"}


class FakeLLM:
    """mode: good | evil | broken"""
    def __init__(self, mode):
        self.mode, self.n_calls, self.n_cached = mode, 0, 0

    def chat_json(self, system, user, images=None, **kw):
        self.n_calls += 1
        if self.mode == "broken":
            raise LLMError("network error")
        rows = [json.loads(l) for l in user.split("\n") if l.startswith("{")]
        key = "cells" if "cells" in system.split("Reply with")[1] else "items"
        out = {}
        for r in rows:
            t = FIX.get(r["text"], r["text"])
            if self.mode == "evil":
                if t == "Tài sản ngắn hạn":
                    t = "Tài sản ngắn hạn 100"            # adds a digit -> must be rejected
                elif t.startswith("Tiền"):
                    t = "xyz"                              # too different -> must be rejected
                elif t.startswith("CÔNG TY"):
                    continue                               # drops the id -> keep the original
            out[r["id"]] = t
        return {key: out}


def cell(r, c, text, y0):
    return {"position": [r, c, 1, 1], "bbox": [c * 100, y0 + r * 30, c * 100 + 90, y0 + r * 30 + 25], "text": text}


def make_data(root):
    cells, outside, gt = root / "cells", root / "outside", root / "gt"
    for d in (cells, outside, gt):
        d.mkdir()
    for page in (1, 2):
        stem = f"FPT_CN_2024_{page}"
        t = [cell(0, 0, "Chi tieu", 200), cell(0, 1, "31/12/2024", 200),
             cell(1, 0, "Tai san ngan han", 200), cell(1, 1, "1.234.567", 200),
             cell(2, 0, "Tien va cac khoan", 200), cell(2, 1, "(500)", 200)]
        g = [dict(c) for c in t]
        g[0]["text"], g[2]["text"], g[4]["text"] = "Chỉ tiêu", "Tài sản ngắn hạn", "Tiền và các khoản"
        (cells / f"{stem}_table_00.json").write_text(json.dumps({"cells": t}), encoding="utf-8")
        (gt / f"{stem}_table_00.json").write_text(json.dumps({"cells": g}), encoding="utf-8")
        o = [{"text": "CONG TY CO PHAN FPT", "bbox": [50, 20, 600, 60]},
             {"text": "Ngay 31 thang 12", "bbox": [50, 500, 600, 540]}]   # below the table (y=500)
        (outside / f"{stem}_outside.json").write_text(json.dumps({"ocr": o}), encoding="utf-8")
    return cells, outside, gt


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cells, outside, gt = make_data(root)
        cfgs = [{"name": "good", "vision": False}, {"name": "evil", "vision": True}, {"name": "broken", "vision": False}]
        res = s8.run(cells, outside, None, None, root / "out", gt_tables=gt, chunk=2,
                     llm_factory=lambda cfg: FakeLLM(cfg["name"]), model_cfgs=cfgs)
        rep = json.loads((root / "out" / "report.json").read_text(encoding="utf-8"))
        b, m = rep["before"], rep["models"]

        # good: everything fixed, numbers unchanged, TEDS up, structure unchanged
        g = m["good"]["after"]
        assert g["teds_gt"] > b["teds_gt"], (g, b)
        assert g["teds_struct_vs_before"] == 1.0 and g["numbers_unchanged_pct"] == 100.0
        assert m["good"]["stats"]["verdict_edited"] == 8   # 2 pages x (2 table cells + 2 outside lines)
        # evil: all 3 kinds are blocked
        e = m["evil"]["stats"]
        assert e["verdict_digits_changed"] == 2 and e["verdict_too_different"] == 2 and e["verdict_missing"] == 2, e
        assert m["evil"]["after"]["numbers_unchanged_pct"] == 100.0
        # broken: original kept, no crash
        assert m["broken"]["stats"]["llm_errors"] > 0
        assert m["broken"]["after"]["teds_gt"] == b["teds_gt"]

        # markdown: text above the table, table, text below; 2 pages merged into 1 file
        md = (root / "out" / "good" / "md" / "FPT_CN_2024.md").read_text(encoding="utf-8")
        i1, i2, i3 = md.index("CÔNG TY CỔ PHẦN FPT"), md.index("| Tài sản ngắn hạn"), md.index("Ngày 31 tháng 12")
        assert i1 < i2 < i3 and md.index("<!-- page 1 -->") < md.index("<!-- page 2 -->")
        # numbers in the md unchanged
        assert "1.234.567" in md and "(500)" in md
        # saved cells keep position/bbox
        saved = json.loads((root / "out" / "good" / "cells" / "FPT_CN_2024_1_table_00.json").read_text("utf-8"))["cells"]
        orig = json.loads((cells / "FPT_CN_2024_1_table_00.json").read_text("utf-8"))["cells"]
        assert [(c["position"], c["bbox"]) for c in saved] == [(c["position"], c["bbox"]) for c in orig]
        print("STEP8: ALL TESTS PASSED")
        print((root / "out" / "report.md").read_text(encoding="utf-8")[:1800])


if __name__ == "__main__":
    main()
