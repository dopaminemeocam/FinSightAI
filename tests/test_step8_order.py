"""test_step8_order.py - tables must be placed correctly between outside text (cells use crop coordinates, text uses page coordinates)."""

import json
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from steps import step8_postprocess as s8


def main():
    tmp = Path(tempfile.mkdtemp())
    for d in ("cells", "out", "yolo"):
        (tmp / d).mkdir()
    cells = [{"position": [0, 0, 1, 1], "text": "Chi tieu", "bbox": [0, 0, 300, 40]},
             {"position": [0, 1, 1, 1], "text": "So tien", "bbox": [300, 0, 600, 40]},
             {"position": [1, 0, 1, 1], "text": "Tien mat", "bbox": [0, 40, 300, 80]},
             {"position": [1, 1, 1, 1], "text": "1.000", "bbox": [300, 40, 600, 80]}]      # y in the CROP image (from 0)
    json.dump({"cells": cells}, open(tmp / "cells" / "ABC_Q1_2025_1_table_00.json", "w"))
    json.dump({"ocr": [{"text": "CONG TY ABC", "bbox": [100, 100, 600, 140]},
                       {"text": "BANG CAN DOI KE TOAN", "bbox": [100, 200, 600, 240]},
                       {"text": "Nguoi lap bieu", "bbox": [100, 1700, 600, 1740]}]},      # y on the PAGE
              open(tmp / "out" / "ABC_Q1_2025_1_outside.json", "w"))
    json.dump({"tables": [{"bbox": [50, 1000, 700, 1400], "conf": 0.9, "crop": "x"}]},
              open(tmp / "yolo" / "ABC_Q1_2025_1.json", "w"))
    pg = s8.collect_pages(tmp / "cells", tmp / "out", tmp / "yolo")["ABC_Q1_2025_1"]
    md = s8.build_page_md(pg["tables"], pg["outside"], 2480, pg["table_y"])
    assert md.index("CONG TY ABC") < md.index("table:") < md.index("Nguoi lap bieu"), md
    # without YOLO -> old behaviour (table pushed to the top): documents why --yolo is needed
    pg2 = s8.collect_pages(tmp / "cells", tmp / "out", None)["ABC_Q1_2025_1"]
    md2 = s8.build_page_md(pg2["tables"], pg2["outside"], 2480, pg2["table_y"])
    assert md2.index("table:") < md2.index("CONG TY ABC"), md2
    # --pages: only the chosen pages (exact match: FPT_..._1 does not pull in FPT_..._10)
    for stem in ("ABC_Q1_2025_2", "ABC_Q1_2025_10"):
        json.dump({"cells": cells}, open(tmp / "cells" / f"{stem}_table_00.json", "w"))
        json.dump({"ocr": [{"text": f"TRANG {stem}", "bbox": [100, 100, 600, 140]}]},
                  open(tmp / "out" / f"{stem}_outside.json", "w"))
    res = s8.run(tmp / "cells", tmp / "out", tmp, None, tmp / "result", tmp / "models.json", None, None, None,
                 False, 40, 0, yolo_dir=tmp / "yolo", no_llm=True, final_dir=tmp / "final", pages_filter=["ABC_Q1_2025_2"])
    docs = "".join(p.read_text(encoding="utf-8") for p in (tmp / "final").glob("*.md"))
    assert "TRANG ABC_Q1_2025_2" in docs and "TRANG ABC_Q1_2025_10" not in docs and "CONG TY ABC" not in docs, docs
    print("STEP8 ORDER: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
