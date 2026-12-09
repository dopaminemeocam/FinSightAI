"""
teds_eval.py - Evaluate the table OCR with TEDS
================================================
TEDS (Tree-Edit-Distance-based Similarity) is the standard table-recognition metric (PubTabNet, ICDAR):
tables become HTML trees (<table><tr><td>...) and the tree edit distance is normalised to [0, 1].
1.0 = identical to the ground truth, 0.0 = completely different.
  - TEDS-Struct : structure only (rows/columns, rowspan/colspan), text ignored
  - TEDS        : structure + cell text

    python tools/teds_eval.py --pred pipeline_predictions/ --gt validation/labels/ [--worst 15]

Both pred and gt are .json files {"cells": [{"position": [row, col, rowspan, colspan], "bbox": [...], "text": "..."}]}
- the format written by step6_match.py and used by validation/labels/*.json.

    pip install apted
"""
from __future__ import annotations

import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from utils.common import load_cells  # noqa: F401  (re-exported: step 8 uses teds_eval.load_cells)

try:
    from apted import APTED, Config
except ImportError:
    print("Missing library. Run: pip install apted")
    sys.exit(1)


# ─── 1. cells -> tree (table > tr > td) ───────────────────────────────────────

class Node:
    __slots__ = ("tag", "colspan", "rowspan", "text", "children")

    def __init__(self, tag, colspan=1, rowspan=1, text=""):
        self.tag = tag
        self.colspan = colspan
        self.rowspan = rowspan
        self.text = text
        self.children = []

    def get_children(self):
        return self.children


def cells_to_tree(cells: list[dict]) -> Node:
    """Cells {position: [r, c, rs, cs], text} -> <table><tr><td> tree."""
    if not cells:
        return Node("table")

    max_row = max(c["position"][0] for c in cells)
    rows: dict[int, list[dict]] = {}
    for c in cells:
        r = c["position"][0]
        rows.setdefault(r, []).append(c)

    root = Node("table")
    for r in range(max_row + 1):
        tr = Node("tr")
        for c in sorted(rows.get(r, []), key=lambda x: x["position"][1]):
            _, _, rs, cs = c["position"]
            text = (c.get("text") or "").strip()
            td = Node("td", colspan=max(cs, 1), rowspan=max(rs, 1), text=text)
            tr.children.append(td)
        root.children.append(tr)
    return root


# ─── 2. APTED costs for rename / delete / insert ──────────────────────────────

class TableConfig(Config):
    """content=True -> compare cell text too; content=False -> structure only."""

    def __init__(self, content: bool = True):
        self.content = content

    def rename(self, node1: Node, node2: Node) -> float:
        if node1.tag != node2.tag:
            return 1.0
        if node1.tag != "td":
            return 0.0
        # both <td>: compare colspan/rowspan first
        struct_diff = 0.0 if (node1.colspan == node2.colspan and
                               node1.rowspan == node2.rowspan) else 0.5
        if not self.content:
            return struct_diff
        if node1.text == node2.text:
            text_diff = 0.0
        else:
            ratio = SequenceMatcher(None, node1.text, node2.text).ratio()
            text_diff = 1.0 - ratio
        return min(1.0, struct_diff + text_diff)

    def children(self, node: Node):
        return node.get_children()

    def insert(self, node: Node) -> float:
        return 1.0

    def delete(self, node: Node) -> float:
        return 1.0


def tree_size(node: Node) -> int:
    return 1 + sum(tree_size(c) for c in node.children)


def teds_score(pred_cells: list[dict], gt_cells: list[dict], content: bool = True) -> float:
    t_pred = cells_to_tree(pred_cells)
    t_gt = cells_to_tree(gt_cells)
    cfg = TableConfig(content=content)
    dist = APTED(t_pred, t_gt, cfg).compute_edit_distance()
    denom = max(tree_size(t_pred), tree_size(t_gt))
    if denom == 0:
        return 1.0
    return 1.0 - dist / denom


# ─── 3. Evaluate a whole folder ───────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="TEDS evaluation of the table OCR pipeline")
    ap.add_argument("--pred", required=True, type=Path, help="prediction JSON folder (from the pipeline)")
    ap.add_argument("--gt", required=True, type=Path, help="ground-truth JSON folder (validation/labels)")
    ap.add_argument("--worst", type=int, default=10, help="print the N images with the lowest TEDS")
    ap.add_argument("--out", type=Path, default=Path("teds_report.json"), help="detailed result file")
    args = ap.parse_args()

    gt_files = sorted(args.gt.glob("*.json"))
    if not gt_files:
        print(f"No .json files in {args.gt}")
        sys.exit(1)

    results = []
    missing = []
    for gt_path in gt_files:
        pred_path = args.pred / gt_path.name
        if not pred_path.exists():
            missing.append(gt_path.name)
            continue
        try:
            gt_cells = load_cells(gt_path)
            pred_cells = load_cells(pred_path)
            s_struct = teds_score(pred_cells, gt_cells, content=False)
            s_full = teds_score(pred_cells, gt_cells, content=True)
            results.append({
                "file": gt_path.name,
                "teds_struct": round(s_struct, 4),
                "teds": round(s_full, 4),
                "n_cells_gt": len(gt_cells),
                "n_cells_pred": len(pred_cells),
            })
        except Exception as e:
            results.append({"file": gt_path.name, "error": str(e)})

    ok = [r for r in results if "error" not in r]
    if not ok:
        print("No file could be evaluated (all failed). Check the JSON format.")
        sys.exit(1)

    avg_struct = sum(r["teds_struct"] for r in ok) / len(ok)
    avg_full = sum(r["teds"] for r in ok) / len(ok)

    print("=" * 60)
    print(f"Ground-truth images        : {len(gt_files)}")
    print(f"With a prediction          : {len(ok)}")
    print(f"Missing prediction (skip)  : {len(missing)}")
    print(f"Errors                     : {len(results) - len(ok)}")
    print("-" * 60)
    print(f"Mean TEDS-Struct (structure only)       : {avg_struct:.4f}")
    print(f"Mean TEDS (structure + content)         : {avg_full:.4f}")
    print("=" * 60)

    ok_sorted = sorted(ok, key=lambda r: r["teds"])
    print(f"\n{args.worst} images with the LOWEST TEDS (look at these first):")
    for r in ok_sorted[:args.worst]:
        print(f"  {r['file']:<30} TEDS={r['teds']:.3f}  TEDS-Struct={r['teds_struct']:.3f}  "
              f"(gt {r['n_cells_gt']} cells / pred {r['n_cells_pred']} cells)")

    args.out.write_text(json.dumps({
        "summary": {"avg_teds_struct": avg_struct, "avg_teds": avg_full,
                    "n_evaluated": len(ok), "n_missing_pred": len(missing)},
        "missing_predictions": missing,
        "per_file": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDetailed report saved: {args.out}")


if __name__ == "__main__":
    main()
