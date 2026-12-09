"""
compare_to_gold.py - accuracy of each LLM run against a "gold" result (all identities hold).
    py -3.10 tools/compare_to_gold.py <gold_folder> <run_1> [<run_2> ...]
e.g. py -3.10 tools/compare_to_gold.py pipeline_output\10_llm_clean pipeline_output\10_20b pipeline_output\10_120b
"Gold" = the default run (y coordinates + auto-repair) where every identity holds -> used as the answer key.
Per (file, statement), over the gold rows that have a code and values:
  codes_found : % of gold codes present in the run
  values_ok   : % of (code, column) pairs where the run has EXACTLY the gold value (on any row with that code)
  extra_rows  : run rows WITHOUT a code or with a code not in gold
  dup_codes   : codes appearing more than once in the run
--hard-from <rules_only_run> scores only what the rules could not solve (the part the LLM really has to do).
"""

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from utils.common import load_json


def load(d):
    return {f.name: load_json(f)["statements"] for f in Path(d).glob("*_clean.json")}


def by_code(rows):
    m = {}
    for r in rows:
        if r["code"]:
            m.setdefault(r["code"], []).append(r)
    return m


ap = argparse.ArgumentParser()
ap.add_argument("gold")
ap.add_argument("runs", nargs="+")
ap.add_argument("--hard-from", help="RULES-ONLY run folder (no LLM): only score the values that run got WRONG/MISSING "
                                    "(the work that really needs the LLM, not diluted by what the rules solved)")
ap.add_argument("--diffs", type=int, default=0, metavar="N",
                help="print up to N values that differ from gold per run (to check against the image: who is right?)")
args = ap.parse_args()
gold = load(args.gold)
hard_run = load(args.hard_from) if args.hard_from else None


def has_value(rm, c, k, gv):
    return any(k < len(r["values"]) and r["values"][k] == gv for r in rm.get(c, []))


print(f"{'run':26s} {'file':20s} {'statement':16s} {'codes_found':>11s} {'values_ok':>9s} {'extra_rows':>10s} {'dup_codes':>9s}")
for run_dir in args.runs:
    run = load(run_dir)
    diffs = []
    tot = [0, 0, 0, 0, 0, 0]       # gold codes, codes found, gold value pairs, correct pairs, extra rows, dup codes
    for fname, g_st in gold.items():
        if fname not in run:          # file missing from this run (e.g. TPB) -> not counted
            continue
        for st, g in g_st.items():
            r_rows = run.get(fname, {}).get(st, {}).get("rows", [])
            gm, rm = by_code(g["rows"]), by_code(r_rows)
            hm = by_code(hard_run.get(fname, {}).get(st, {}).get("rows", [])) if hard_run else None
            g_codes, pairs_list = [], []
            for c, rs in gm.items():
                gr = next((r for r in rs if any(v is not None for v in r["values"])), None)
                if gr is None:
                    continue
                ps = [(c, k, gv) for k, gv in enumerate(gr["values"]) if gv is not None
                      and (hm is None or not has_value(hm, c, k, gv))]
                if ps:
                    g_codes.append(c); pairs_list += ps
            found = [c for c in g_codes if c in rm]
            pairs = len(pairs_list)
            ok = sum(1 for c, k, gv in pairs_list if has_value(rm, c, k, gv))
            for c, k, gv in pairs_list:
                if not has_value(rm, c, k, gv):
                    got = [r["values"][k] for r in rm.get(c, []) if k < len(r["values"])]
                    diffs.append((fname.replace("_clean.json", ""), st, c, g["columns"][k] if k < len(g["columns"]) else k,
                                  gv, got[:2] if got else "(no row with this code)"))
            extra = sum(1 for r in r_rows if not r["code"] or r["code"] not in gm)
            dups = sum(1 for rs in rm.values() if len(rs) > 1)
            for i, v in enumerate((len(g_codes), len(found), pairs, ok, extra, dups)):
                tot[i] += v
            print(f"{Path(run_dir).name[:26]:26s} {fname[:20]:20s} {st[:16]:16s} "
                  f"{100 * len(found) / max(1, len(g_codes)):10.0f}% {100 * ok / max(1, pairs):8.0f}% {extra:10d} {dups:9d}")
    print(f"{Path(run_dir).name[:26]:26s} {'TOTAL':20s} {'':16s} {100 * tot[1] / max(1, tot[0]):10.0f}% "
          f"{100 * tot[3] / max(1, tot[2]):8.0f}% {tot[4]:10d} {tot[5]:9d}\n")
    for d in diffs[:args.diffs]:
        print(f"   diff: {d[0]} | {d[1]} | code {d[2]} | column {d[3]} | gold {d[4]:,} | run {d[5]}")
    if args.diffs:
        print()
