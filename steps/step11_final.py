"""
step11_final.py - Build the complete report with the CLEAN tables of step 10 (runs after step 10 in main.py).

Input : step 6 output (cells, outside text), step 8 (LLM-fixed text, if any), step 9 and step 10 (*_clean.json).
Output: <out>/<REPORT>.md - like step 8's complete markdown, but the 3 core statements (balance sheet, income,
        cash flow) are REPLACED by the cleaned tables (code, item, note, values per period), with an appendix of
        identity checks at the end. Notes / other tables are kept (with step 8 text fixes, if any).
        Tables dropped by step 9 as duplicates / fake tables are left out.

    py -3.10 steps/step11_final.py --pipeline-output pipeline_output --clean pipeline_output\\10_llm_clean --out pipeline_output\\final_reports_clean
Needs a recent step 9 + step 10 output (cells with "src", statements[...]["table_rows"]); otherwise tables stay as OCR'd.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from steps import step8_postprocess as s8
from utils.common import load_json

MOD_FLAGS = {"value_fixed_by_identity", "ghost_value_removed", "code_corrected", "code_from_reference",
             "code_cleared", "code_from_name"}


def fmt_num(v) -> str:
    """1234567 -> '1.234.567'; -1234 -> '(1.234)'; None -> ''."""
    if v is None:
        return ""
    s = f"{abs(int(v)):,}".replace(",", ".")
    return f"({s})" if v < 0 else s


def _cell(t) -> str:
    return str(t if t is not None else "").replace("|", "\\|").replace("\n", " ").strip()


def render_clean_table(columns: list[str], rows: list[dict], note: str = "") -> str:
    # column headers stay in Vietnamese, like the rest of the report body
    head = ["Mã số", "Chỉ tiêu", "Thuyết minh"] + [_cell(c) or f"Cột {i + 1}" for i, c in enumerate(columns)]
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---:" if i >= 3 else ":---" for i in range(len(head))]) + " |"]
    flagged = False
    for r in rows:
        mark = " †" if MOD_FLAGS & set(r.get("flags", [])) else ""
        flagged = flagged or bool(mark)
        vals = (list(r.get("values") or []) + [None] * len(columns))[:len(columns)]
        out.append("| " + " | ".join([_cell(r.get("code")), _cell(r.get("name")) + mark, _cell(r.get("note"))]
                                    + [fmt_num(v) for v in vals]) + " |")
    md = "\n".join(out)
    if flagged:
        md += "\n\n† code or value was corrected automatically (details in the step 10 JSON: flags, replaced_values)."
    return (note + "\n" + md) if note else md


def _page_of(table_stem: str) -> str:
    return re.sub(r"_table_\d+$", "", table_stem)


def _doc_of(page_stem: str) -> str:
    m = s8.DOC_RE.match(page_stem)
    return m.group(1) if m else page_stem


def load_clean(clean_dir: Path) -> dict[str, dict]:
    return {p.name[:-len("_clean.json")]: load_json(p)
            for p in sorted(clean_dir.glob("*_clean.json"))}


def kept_stems(step9_dir: Path | None) -> dict[str, set[str]]:
    """doc -> tables (crop image stems) kept by step 9. Empty for an old step 9 output (no 'src')."""
    out: dict[str, set[str]] = {}
    if not step9_dir or not step9_dir.exists():
        return out
    for f in step9_dir.glob("*.json"):
        if f.stem.endswith("_clean"):
            continue
        d = load_json(f)
        stems = {c["src"] for t in d.get("tables", []) for c in t.get("cells", []) if c.get("src")}
        if stems:
            out[f.stem] = stems
    return out


def appendix(doc: str, clean: dict) -> str:
    lines = ["## Appendix: accounting identity checks (automatic)", ""]
    for code, st in clean["statements"].items():
        ch = st.get("checks", [])
        ok = sum(1 for c in ch if c["status"] == "ok")
        lines.append(f"- **{st.get('statement_name', code)}**: {ok}/{len(ch)} identities hold")
        for c in ch:
            if c["status"] == "mismatch":
                lines.append(f"  - MISMATCH [{c['column']}] {c['check']}: printed {fmt_num(c['expected'])}, "
                             f"computed {fmt_num(c['computed'])}")
    return "\n".join(lines)


def build(pipeline_output: Path, clean_dir: Path, out_dir: Path, images_dir: Path | None = None,
          step9_dir: Path | None = None, source: str | None = "auto") -> dict:
    cells_dir, outside_dir = pipeline_output / "06_matched_cells", pipeline_output / "08_outside_text"
    pages = s8.collect_pages(cells_dir, outside_dir, pipeline_output / "04_yolo_detect")
    # text / cells fixed by the LLM in step 8 (if any)
    mdir = None
    pp = pipeline_output / "08_postprocess"
    if source == "auto" and pp.exists():
        cand = [d for d in sorted(pp.iterdir()) if d.is_dir() and d.name != "original" and (d / "cells").exists()]
        mdir = cand[0] if cand else None
    elif source and source not in ("auto", "original") and (pp / source).exists():
        mdir = pp / source
    if mdir:
        for stem, d in pages.items():
            for fname in list(d["tables"]):
                f = mdir / "cells" / fname
                if f.exists():
                    d["tables"][fname] = load_json(f).get("cells", d["tables"][fname])
            f = mdir / "outside" / f"{stem}_outside.json"
            if f.exists():
                d["outside"] = load_json(f).get("ocr", d["outside"])
    clean_by_doc = load_clean(clean_dir)
    keep = kept_stems(step9_dir or (pipeline_output / "09_consolidated_reports"))

    # override[page][table_file] = replacement markdown ("" = drop)
    override: dict[str, dict[str, str]] = defaultdict(dict)
    stats = {"replaced_tables": 0, "continued_tables": 0, "dropped_tables": 0, "documents": 0, "unmapped_statements": 0}
    mapped = set()
    for doc, clean in clean_by_doc.items():
        for code, st in clean["statements"].items():
            trs = st.get("table_rows") or []
            if not trs:
                stats["unmapped_statements"] += 1
                continue
            for tr in trs:
                srcs = tr.get("sources") or []
                if not srcs:
                    stats["unmapped_statements"] += 1
                    continue
                md = render_clean_table(st.get("columns", []), st["rows"][tr["start"]:tr["end"]])
                for k, src in enumerate(srcs):
                    page, fname = _page_of(src), src + ".json"
                    mapped.add(fname)
                    if k == 0:
                        override[page][fname] = f"<!-- table: {fname} (clean table from step 10: {tr['title']}) -->\n" + md
                        stats["replaced_tables"] += 1
                    else:
                        override[page][fname] = f"<!-- table: {fname} -->\n*(continuation of the table above — merged)*"
                        stats["continued_tables"] += 1
    # tables no longer in step 9 (duplicates / fake tables) -> drop
    for stem, d in pages.items():
        doc = _doc_of(stem)
        if doc in keep:
            for fname in d["tables"]:
                if fname not in mapped and fname[:-5] not in keep[doc]:
                    override[stem][fname] = ""
                    stats["dropped_tables"] += 1

    page_md = {}
    for stem, d in pages.items():
        md = s8.build_page_md(d["tables"], d["outside"], s8._page_width(images_dir, stem), d.get("table_y"),
                              override.get(stem))
        if md:
            page_md[stem] = md
    docs = s8.merge_documents(page_md)
    out_dir.mkdir(parents=True, exist_ok=True)
    for doc, md in docs.items():
        if doc in clean_by_doc:
            md = md + "\n\n" + appendix(doc, clean_by_doc[doc])
        (out_dir / f"{doc}.md").write_text(md, encoding="utf-8")
    stats["documents"] = len(docs)
    stats["source"] = mdir.name if mdir else "original"
    return stats


def main():
    ap = argparse.ArgumentParser(description="Build the complete report with the clean tables of step 10")
    ap.add_argument("--pipeline-output", required=True, type=Path)
    ap.add_argument("--clean", required=True, type=Path, help="step 10 *_clean.json folder")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--images", type=Path, help="original page images (page width for the layout)")
    ap.add_argument("--source", default="auto", help="auto | original | <step 8 model name>")
    a = ap.parse_args()
    print(build(a.pipeline_output, a.clean, a.out, a.images, source=a.source))


if __name__ == "__main__":
    main()
