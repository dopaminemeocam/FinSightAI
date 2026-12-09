"""
diag_step10.py - print a step 10 result as a table for visual inspection.
    py -3.10 tools/diag_step10.py pipeline_output\\10_llm_clean\\FPT_Q1_2025_clean.json
Marks: [y]=y coordinates [r]=rules [l]=LLM [v]=vision  *dup = repeated code  ?code = invalid/missing code
       !unv = number not found in the source cell
Then compare suspicious rows with the step 9 .md (same name) to tell source errors from LLM errors.
"""

import sys
from collections import Counter

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from utils.common import load_json

d = load_json(sys.argv[1])
print("model:", d.get("model"))
for st_code, st in d["statements"].items():
    print(f"\n=== {st_code}  columns: {st['columns']}")
    cnt = Counter(r["code"] for r in st["rows"] if r["code"])
    for i, r in enumerate(st["rows"]):
        tag = []
        if r["code"] and cnt[r["code"]] > 1:
            tag.append("*dup")
        if not r["code"] and any(v is not None for v in r["values"]):
            tag.append("?code")
        if "unverified_number" in r.get("flags", []):
            tag.append("!unv")
        tag.insert(0, "[" + r.get("src", "?")[0] + "]")
        vals = " | ".join("-" if v is None else f"{v:>18,}" for v in r["values"])
        print(f"{i:3d} {str(r['code'] or ''):>4} {r['name'][:38]:38s} {vals}  {' '.join(tag)}")
    for c in st["checks"]:
        if c["status"] == "mismatch":
            print(f"  MISMATCH [{c['column']}] {c['check']}: printed {c['expected']:,} vs computed {c['computed']:,}"
                  f" (missing {c['missing_components']})")
print("\nwarnings:", Counter(w["issue"] for w in d["warnings"]))
for w in d["warnings"]:
    if w["issue"] in ("extra_values_dropped", "rows_dropped", "llm_failed"):
        print("  ", w)
