"""
compare_runs.py - compare the step 10 results of several runs (e.g. gpt-oss-20b vs gpt-oss-120b).
    py -3.10 tools/compare_runs.py pipeline_output\\10_20b pipeline_output\\10_120b
Each folder = one run (*_clean.json files). Prints one line per (file, statement, run):
    rows | identities ok/mismatch | warnings by kind | LLM calls
and one TOTAL line per run.
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from utils.common import load_json

runs = [Path(a) for a in sys.argv[1:]]
if len(runs) < 1:
    sys.exit("Usage: py -3.10 tools/compare_runs.py <run_folder_1> [<run_folder_2> ...]")

tot = {}
names = sorted({p.name for r in runs for p in r.glob("*_clean.json")})
print(f"{'file':22s} {'statement':17s} {'model':22s} {'rows':>4s} {'ok':>4s} {'bad':>4s}  warnings")
for name in names:
    for r in runs:
        f = r / name
        if not f.exists():
            continue
        d = load_json(f)
        model = (d.get("model") or "-")[-22:]
        warn = Counter(w["issue"] for w in d["warnings"])
        warn.pop("orphan_item", None)
        t = tot.setdefault(str(r), [0, 0, 0, 0])
        for st, v in d["statements"].items():
            ok = sum(1 for c in v["checks"] if c["status"] == "ok")
            bad = sum(1 for c in v["checks"] if c["status"] == "mismatch")
            t[0] += len(v["rows"]); t[1] += ok; t[2] += bad
            print(f"{name[:22]:22s} {st:17s} {model:22s} {len(v['rows']):4d} {ok:4d} {bad:4d}  "
                  f"{dict(warn) if st == list(d['statements'])[0] else ''}")
        t[3] += d.get("llm_stats", {}).get("calls", 0)
print("\nTOTAL")
for r, (rows, ok, bad, calls) in tot.items():
    pct = 100 * ok / (ok + bad) if ok + bad else 0
    print(f"  {r}: {rows} rows | identities ok {ok}/{ok + bad} ({pct:.0f}%) | {calls} LLM calls")
