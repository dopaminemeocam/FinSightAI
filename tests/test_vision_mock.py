"""test_vision_mock.py - step10_vision against a fake server (no network / API key)."""

import base64
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from steps import step10_llm_cleanup as s10
from steps import step10_vision as sv
from utils.llm_client import LLM
from tests.test_helpers import QuietHandler, reference_for, start_server

SEEN = {"images": 0, "calls": 0}


class Handler(QuietHandler):
    def do_POST(self):
        payload = self.read_json()
        SEEN["calls"] += 1
        content = payload["messages"][-1]["content"]
        assert isinstance(content, list), "images must be sent as a list of content parts"
        urls = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
        assert urls and urls[0].startswith("data:image/jpeg;base64,"), urls[:1]
        SEEN["images"] += len(urls)
        if "response_format" in payload:                      # simulate a server rejecting the parameter
            self.send_json({}, 400); return
        im = Image.open(io.BytesIO(base64.b64decode(urls[0].split(",", 1)[1])))
        if im.height > 450:                                   # simulate an output-token limit
            self.send_json({"error": {"message": "Request too large for model x on output tokens per minute"}}, 429)
            SEEN["too_large"] = SEEN.get("too_large", 0) + 1
            return
        user_text = " ".join(c["text"] for c in content if c["type"] == "text")
        SEEN.setdefault("hints", []).append("exactly 2 entries" in user_text)
        top = im.getpixel((im.width // 2, 5))[0] > 200             # top half: red
        rows = ([{"code": "100", "name": "A. TÀI SẢN NGẮN HẠN", "note": None, "values": ["2.000", "1.500"]},
                 {"code": "110", "name": "1. Tiền", "note": "V.1", "values": ["(500)", "-"]}] if top else
                [{"code": "110", "name": "1. Tiền", "note": "V.1", "values": ["(500)", "-"]},      # overlap row
                 {"code": "120", "name": "2. Đầu tư", "note": None, "values": ["300", "200"]}])
        resp = {"columns": ["Cuối kỳ", "Đầu năm"], "rows": rows}
        self.send_chat("```json\n" + json.dumps(resp, ensure_ascii=False) + "\n```")


def main():
    url = start_server(Handler)
    tmp = Path(tempfile.mkdtemp())
    crops = tmp / "po" / "04_table_crops"; crops.mkdir(parents=True)
    for k, stem in enumerate(("T_Q1_2025_1_table_00", "T_Q1_2025_2_table_00")):
        im = Image.new("RGB", (3000, 2000), "white")                  # vertical gradient: top/bottom halves differ
        d = ImageDraw.Draw(im)
        for y in range(2000):
            d.line([(0, y), (3000, y)], fill=(int(255 * (1 - y / 2000)), 255 - 30 * k, 255))
        im.save(crops / f"{stem}.jpg")
    (tmp / "in").mkdir()
    cells = [{"position": [0, 0, 1, 1], "text": "x", "src": "T_Q1_2025_1_table_00"},
             {"position": [5, 0, 1, 1], "text": "y", "src": "T_Q1_2025_2_table_00"}]      # table spanning 2 pages
    doc = {"company_code": "T", "report_code": "Q1", "year": "2025", "company_name": "T",
           "tables": [{"statement": "BẢNG CÂN ĐỐI KẾ TOÁN", "title": "BCĐKT", "cells": cells},
                      {"statement": "THUYẾT MINH", "title": "note", "cells": cells}]}
    (tmp / "in" / "T_Q1_2025.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    args = SimpleNamespace(inp=tmp / "in", out=tmp / "out", pipeline_output=tmp / "po", only=None,
                           max_tables=0, files=None, dry_run=False, max_side=1000)
    llm = LLM(url, "mock-vision", None, reasoning_effort="low", sleep=0, cache_dir=tmp / "out" / "_c")
    res = sv.run(args, llm)
    r = res["T_Q1_2025.json"]
    st = r["statements"]["BALANCE_SHEET"]
    assert len(r["statements"]) == 1, "the THUYẾT MINH table must be skipped"
    assert SEEN["calls"] >= 2 and SEEN["images"] >= 2 and "response_format" in llm.drop or "reasoning" in llm.drop
    # both images of the same table return the same rows -> de-duplicated over the whole table
    assert [x["code"] for x in st["rows"]] == ["100", "110", "120"], [x["code"] for x in st["rows"]]
    assert st["columns"] == ["Cuối kỳ", "Đầu năm"], st
    assert SEEN.get("too_large", 0) >= 2, SEEN                      # every full image is refused, then split
    assert SEEN["hints"][0] is False and SEEN["hints"][-1] is True, SEEN["hints"]   # image 2 gets the column hint
    assert st["rows"][1]["note"] == "V.1", st["rows"][1]
    assert st["rows"][1]["values"] == [-500, None] and st["rows"][1]["src"] == "vision", st["rows"][1]
    assert st["rows"][2]["values"] == [300, 200], st["rows"][2]
    assert r["mode"] == "vision" and r["llm_stats"]["calls"] >= 2
    assert any(w["issue"] == "repeated_rows_dropped" and w["count"] == 3 for w in r["warnings"]), r["warnings"]
    # the image sent was downscaled
    img = sv.load_image(crops / "T_Q1_2025_1_table_00.jpg", 1000)
    assert max(Image.open(io.BytesIO(img)).size) <= 1000
    # re-run -> cache
    llm2 = LLM(url, "mock-vision", None, cache_dir=tmp / "out" / "_c")
    sv.run(args, llm2)
    assert llm2.n_calls == 0 and llm2.n_cached >= 2, (llm2.n_calls, llm2.n_cached)
    # repeated rows -> first kept; --repair only fills missing codes, never changes existing ones
    rows = [{"code": "100", "name": "A. TÀI SẢN", "note": None, "values": [1, 2]},
            {"code": None, "name": "1. Tiền", "note": None, "values": [3, 4]},
            {"code": "100", "name": "A. TÀI SẢN", "note": None, "values": [1, 2]},
            {"code": None, "name": "1. Tiền", "note": None, "values": [3, 4]},
            {"code": None, "name": "Tiêu đề mục", "note": None, "values": [None, None]},
            {"code": None, "name": "Tiêu đề mục", "note": None, "values": [None, None]}]
    out, dropped = sv.drop_repeated_rows(rows)
    assert len(out) == 4 and dropped == 2, (len(out), dropped)       # two identical headings are both kept
    probe = [{"code": "140", "name": "1. Tiền", "note": None, "values": [1], "src": "vision"},   # "wrong" code read from the image
             {"code": None, "name": "2. Các khoản tương đương tiền", "note": None, "values": [2], "src": "vision"}]
    stat = s10.repair_codes(probe, reference_for("BALANCE_SHEET"), fix_existing=False)
    assert probe[0]["code"] == "140" and probe[1]["code"] == "112" and stat["corrected"] == 0, (probe, stat)
    print("\nVISION: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
