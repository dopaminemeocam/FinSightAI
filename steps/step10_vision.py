"""
step10_vision.py - Step 10, vision mode: read the core statement tables DIRECTLY FROM THE IMAGE with a
vision model. Skips OCR / merged cells: each table crop (04_table_crops/<stem>.jpg) is sent to the model,
which returns rows [code, name, note, values...]. Output has the same <name>_clean.json format as
step10_llm_cleanup.py, so compare_runs.py / compare_to_gold.py work on it.

Needs a recent step 9 output (every cell has "src" = crop image name).

Example:
    py -3.10 steps/step10_vision.py --in pipeline_output\\09_consolidated_reports ^
        --pipeline-output pipeline_output --out pipeline_output\\10_vision ^
        --provider groq --model <vision-model> --only BALANCE_SHEET --max-tables 1

--dry-run only lists the images that would be sent (no API calls).
By default there is no auto-repair: the result is the RAW model output (for a fair comparison).
--repair: fill missing codes from the reference list + fix numbers using the identities (codes the model
read are NOT changed: codes read from the image are reliable, and fixing them by name broke the income statement).
Rows the model repeated are always dropped (first one kept); see the "repeated_rows_dropped" warning.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from steps import step10_llm_cleanup as s10
from utils.common import REFERENCE_CSV, find_image, load_json, save_json
from utils.llm_client import PROVIDERS, LLMError, LLMFatal, LLMTooLarge, build_llm
from utils.prompts import load_prompt

SYSTEM_PROMPT = load_prompt("step10_vision_system.txt")

USER_PROMPT = load_prompt("step10_vision_user.txt")
CROP_EXTS = (".jpg", ".jpeg", ".png")


def columns_hint(columns):
    if not columns:
        return ""
    return (f" The period columns are, in order: {json.dumps(columns, ensure_ascii=False)} - so every row's "
            f"\"values\" list must have exactly {len(columns)} entries.")


def row_to_list(r):
    """Row object {"code","name","note","values"} (or an old-style list) -> [code, name, note, v1, ...]."""
    if isinstance(r, dict):
        return [r.get("code"), r.get("name"), r.get("note"), *(r.get("values") or [])]
    return r


def load_image(path, max_side, max_bytes=3_500_000):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    scale = min(1.0, max_side / max(im.size))
    if scale < 1.0:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    q = 90
    while True:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q)
        if buf.tell() <= max_bytes or q <= 50:
            return buf.getvalue()
        q -= 10
        im = im.resize((round(im.width * 0.85), round(im.height * 0.85)), Image.LANCZOS)


def split_image_bytes(img_bytes, overlap=0.08):
    """Split the image into top / bottom halves with ~8% overlap so no row is cut in the middle."""
    from PIL import Image
    im = Image.open(io.BytesIO(img_bytes))
    w, h = im.size
    mid, ov = h // 2, int(h * overlap)
    out = []
    for box in ((0, 0, w, mid + ov), (0, mid - ov, w, h)):
        buf = io.BytesIO()
        im.crop(box).convert("RGB").save(buf, "JPEG", quality=90)
        out.append(buf.getvalue())
    return out


def read_image(llm, img, system, user, depth=0, max_depth=3):
    """Call the model; if the request is too large (output token limit) split the image in half and read
    each half. -> list of result objects, top to bottom."""
    try:
        return [llm.chat_json(system, user, images=[img])]
    except LLMTooLarge:
        if depth >= max_depth:
            raise
        print(f"    image too large for the token limit -> splitting in half (level {depth + 1})")
        out = []
        for part in split_image_bytes(img):
            out += read_image(llm, part, system, user, depth + 1, max_depth)
        return out


def merge_strip_rows(row_lists, window=8):
    """Join the rows of image strips; drop overlap rows already present in the last `window` rows."""
    def key(r):
        name = s10.norm_name(r[1] if len(r) > 1 else "")
        return (str(r[0] or ""), name, tuple(str(x) for x in r[3:]))
    out = []
    for rows in row_lists:
        tail = {key(r) for r in out[-window:]}
        out.extend(r for r in rows if key(r) not in tail)
    return out


def drop_repeated_rows(rows):
    """Vision models sometimes REPEAT a whole block of rows. Keep the first occurrence of each identical row
    (same code, name, values); rows without code and without values (section headings) are always kept."""
    seen, out, dropped = set(), [], 0
    for r in rows:
        if r["code"] or any(x is not None for x in r["values"]):
            k = (r["code"], s10.norm_name(r["name"]), tuple(r["values"]))
            if k in seen:
                dropped += 1
                continue
            seen.add(k)
        out.append(r)
    return out, dropped


def _read_table_image(llm, img_path, st_name, title, columns, max_side):
    img = load_image(img_path, max_side)
    objs = read_image(llm, img, SYSTEM_PROMPT,
                      USER_PROMPT.format(statement=st_name, title=title, hint=columns_hint(columns)))
    return {"columns": next((o.get("columns") for o in objs if o.get("columns")), []),
            "rows": merge_strip_rows([[row_to_list(r) for r in (o.get("rows") or [])] for o in objs])}


def process_file(path, llm, out_dir, crops_dir, args):
    doc = load_json(path)
    base = Path(path).stem
    warnings, statements = [], {}
    calls0, cached0 = (llm.n_calls, llm.n_cached) if llm else (0, 0)
    tables = [t for t in doc.get("tables", []) if t["statement"] in s10.STATEMENT_CODE
              and (not args.only or s10.STATEMENT_CODE[t["statement"]] == args.only)]
    if args.max_tables:
        tables = tables[:args.max_tables]
    for ti, t in enumerate(tables, 1):
        st_name = t["statement"]
        st_code = s10.STATEMENT_CODE[st_name]
        title = t.get("title") or st_name
        st = statements.setdefault(st_code, {"statement_name": st_name, "columns": [], "rows": [], "tables": []})
        stems = s10.table_source_stems(t)
        start_row = len(st["rows"])
        tbl_rows = []                     # rows of every image of this table (de-duplicated once at the end)
        if not stems:
            warnings.append({"table": title, "issue": "no_source_image",
                             "detail": "cells have no 'src' - re-run the current step 9"})
            continue
        for stem in stems:
            img_path = find_image(crops_dir, stem, CROP_EXTS)
            if img_path is None:
                warnings.append({"table": title, "issue": "image_missing", "stem": stem})
                continue
            print(f"  [{ti}/{len(tables)}] {st_code} | {title[:40]} | image {img_path.name}")
            if args.dry_run:
                continue
            try:
                obj = _read_table_image(llm, img_path, st_name, title, st["columns"], args.max_side)
            except LLMFatal:
                raise
            except (LLMError, OSError) as e:
                warnings.append({"table": title, "stem": stem, "issue": "llm_failed", "detail": str(e)})
                print(f"    ! {e}", file=sys.stderr)
                continue
            cols = [str(c) for c in (obj.get("columns") or [])]
            if not st["columns"] and cols:
                st["columns"] = cols
            raw_rows = obj["rows"]
            n_val = len(st["columns"]) or max((len(r) - 3 for r in raw_rows), default=0)
            rows = s10.normalize_rows(raw_rows, n_val, None, title, warnings)
            for r in rows:
                r["src"] = "vision"
            tbl_rows.extend(rows)
        if tbl_rows:
            tbl_rows, n_rep = drop_repeated_rows(tbl_rows)
            if n_rep:
                warnings.append({"table": title, "issue": "repeated_rows_dropped", "count": n_rep})
            st["rows"].extend(tbl_rows)
        st["tables"].append(title)
        s10._record_table(st, title, t, start_row)
    if args.dry_run:
        return None
    repair = getattr(args, "repair", False)
    reference = {}
    if repair:
        ref_path = getattr(args, "reference", None) or REFERENCE_CSV
        reference = s10.load_reference(ref_path) if Path(ref_path).exists() else {}
    s10.finalize_statements(statements, warnings, reference, repair=repair, fix_existing=False, vision=True)
    result = {k: doc.get(k) for k in ("company_code", "report_code", "year", "company_name")}
    result.update({"model": llm.model, "mode": "vision", "statements": statements, "warnings": warnings,
                   "llm_stats": {"calls": llm.n_calls - calls0, "cached": llm.n_cached - cached0}})
    save_json(result, out_dir / f"{base}_clean.json")
    return result


def run(args, llm):
    in_path = Path(args.inp)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = Path(args.pipeline_output) / "04_table_crops"
    if not crops_dir.exists():
        sys.exit(f"Crop image folder not found: {crops_dir.resolve()}")
    files = [in_path] if in_path.is_file() else sorted(
        p for p in in_path.glob("*.json") if not p.stem.endswith("_clean"))
    if not files:
        sys.exit(f"No .json files in {in_path.resolve()}")
    results = {}
    for f in files:
        if args.files and not any(k in f.stem for k in args.files):
            continue
        print(f"== {f.name}")
        results[f.name] = process_file(f, llm, out_dir, crops_dir, args)
    return results


def main():
    ap = argparse.ArgumentParser(description="Read financial tables from images with a vision model")
    ap.add_argument("--in", dest="inp", required=True, type=Path, help="step 9 JSON folder (with 'src' on cells)")
    ap.add_argument("--pipeline-output", required=True, type=Path, help="pipeline_output folder (has 04_table_crops)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--provider", choices=list(PROVIDERS), default="groq")
    ap.add_argument("--model", required=True, help="a VISION-capable model of the provider")
    ap.add_argument("--base-url"); ap.add_argument("--api-key")
    ap.add_argument("--reasoning-effort", default="none", choices=["", "none", "low", "medium", "high"],
                    help="'none' = do not send the reasoning-effort parameter")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--max-side", type=int, default=1800, help="max long side of the image sent (px)")
    ap.add_argument("--sleep", type=float, default=3.0)
    ap.add_argument("--max-retries", type=int, default=6)
    ap.add_argument("--only", choices=list(s10.CHECKS))
    ap.add_argument("--max-tables", type=int, default=0)
    ap.add_argument("--files", nargs="*", help="only files whose name contains one of these strings (e.g. FPT_Q1)")
    ap.add_argument("--repair", action="store_true",
                    help="apply the auto-repairs (codes from the reference list, identity fixes) to the vision result")
    ap.add_argument("--reference", type=Path, help="reference code CSV (default: data/tt200_reference.csv)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only list the images, no API calls")
    a = ap.parse_args()
    llm = None if a.dry_run else build_llm(a, a.out)
    try:
        res = run(a, llm)
    except LLMFatal as e:
        sys.exit(f"\nLLM STOPPED:\n{e}")
    if not a.dry_run:
        s10.print_summary(res)
        print(f"\nLLM: {llm.n_calls} calls, {llm.n_cached} cache hits")


if __name__ == "__main__":
    main()
