"""
check_structure_threshold.py - find out which TATR confidence threshold a finished run used, from its step 5 output.

Step 5 keeps only the rows, columns and spanning cells whose score is >= the threshold and writes that score into
every object of <image>.json. The lowest score in a run's structure folder therefore bounds the threshold it used:
  - any score in [0.3, 0.5)  -> the run used a threshold <= that score (the old default 0.3), not 0.5;
  - every score >= 0.5       -> consistent with 0.5 (with 0.3, 1,000 tables almost always contain some 0.3-0.5 objects).

    py -3.10 tools/check_structure_threshold.py validation_predictions\\_structure
    py -3.10 tools/check_structure_threshold.py teds_ocr_comparison\\05_structure_shared

Pass the STRUCTURE folder (files with "label", "bbox", "score"), not the prediction folder with "cells".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    files = sorted(folder.glob("*.json"))
    if not files:
        raise SystemExit(f"No .json files in {folder}")

    scores, empty, bad = [], 0, 0
    files_below = {}                       # file -> number of objects with score < 0.5
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            bad += 1
            continue
        if not isinstance(data, list):     # prediction file ({"cells": ...}) or other format
            bad += 1
            continue
        if not data:
            empty += 1                     # invalid structure written as []
            continue
        s = [float(o["score"]) for o in data if "score" in o]
        scores += s
        n = sum(1 for x in s if x < 0.5)
        if n:
            files_below[f.name] = n

    print(f"Folder              : {folder}")
    print(f"Files               : {len(files)}  (empty structure: {empty}, not a structure file: {bad})")
    if not scores:
        raise SystemExit("No scores found: is this the structure folder of step 5?")
    below = sum(1 for x in scores if x < 0.5)
    print(f"Objects             : {len(scores)}")
    print(f"Lowest score        : {min(scores):.4f}")
    print(f"Objects with < 0.5  : {below}  in {len(files_below)} files")
    for name, n in sorted(files_below.items(), key=lambda kv: -kv[1])[:5]:
        print(f"    e.g. {name}: {n}")

    lo = min(scores)
    if all(x == 1.0 for x in scores):
        print("\nAll scores are 1.0: this looks like the hand-made ground truth, not a TATR run.")
    elif lo < 0.5:
        print(f"\nConclusion: the run kept objects down to {lo:.3f}, so its threshold was <= {lo:.3f} "
              f"(the old default 0.3), NOT 0.5.")
    else:
        print("\nConclusion: no object below 0.5, consistent with threshold 0.5.")


if __name__ == "__main__":
    main()
