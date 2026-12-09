r"""
step8_postprocess.py - Step 8: score -> LLM fix -> score again -> merge into one Markdown file.

Runs after steps 1-7. Reads:
    06_matched_cells/*.json          tables (cells: position, bbox, text)      <- step 6
    08_outside_text/*_outside.json   text outside tables (ocr: text, bbox)     <- step 6
    04_table_crops/*.jpg             table crops (only sent to vision models)
    <input>/<page>.png|jpg           page images (page width + images for vision models)

Flow:
  1. SPLIT     tables (cells) | outside text                      (already done by step 6)
  2. SCORE #1  tables: intrinsic metrics + TEDS / TEDS-Struct (with ground truth: --gt-tables)
               text  : intrinsic metrics + CER / WER (with ground truth: --gt-text)
  3. LLM FIX   outside text: free OCR fixes (Vietnamese diacritics, confused letters...)
               tables      : ONLY the text in cells. Numeric / empty cells are never sent; for mixed cells every
                             digit run must stay identical, otherwise the edit is rejected.
                             position / bbox / row and column counts are never touched.
  4. SCORE #2  same metrics + "TEDS vs before LLM" (structure must be 1.0) + digit invariance check
  5. MERGE     tables + outside text interleaved by y -> <page>.md, pages -> <COMPANY>_<REPORT>_<YEAR>.md

Every model in config/llm_models.json does ALL of the above in its own folder; report.md compares them.
Models with "vision": true also receive the image.

Example:
    py -3.10 steps/step8_postprocess.py --cells pipeline_output\06_matched_cells ^
        --outside pipeline_output\08_outside_text --images pipeline_input ^
        --crops pipeline_output\04_table_crops --out pipeline_output\08_postprocess
    ... --score-only                      # score only, no LLM
    ... --models gpt-oss-20b --max-pages 2  # cheap trial
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root (when run as a script)

from utils.llm_client import LLM, LLMFatal           # noqa: E402
from steps import step7_markdown as s7               # noqa: E402  (table/text -> markdown helpers)
from utils.common import LLM_MODELS_JSON, find_image, load_json, save_json   # noqa: E402
from utils.prompts import load_prompt                 # noqa: E402

try:                                                 # teds_eval exits if apted is missing
    from tools import teds_eval
    HAVE_TEDS = True
except (SystemExit, ImportError):
    teds_eval, HAVE_TEDS = None, False

try:
    from rapidfuzz.distance import Levenshtein as _Levenshtein
except ImportError:                                  # optional dependency
    _Levenshtein = None

DOC_RE = re.compile(r"^(.+)_(\d+)$")                 # <COMPANY>_<REPORT>_<YEAR>_<PAGE>
ROW_GAP = 25

# ─── 1. SCORING ──────────────────────────────────────────────────────────────
_TONES = {"̀", "́", "̉", "̃", "̣"}
_VI_SYL = re.compile(
    r"^(?:ngh|gh|gi|kh|ng|nh|ph|qu|th|tr|ch|[bcdđghklmnpqrstvx])?"
    r"[aăâeêioôơuưy]{1,3}(?:ch|ng|nh|[cmnpt])?$")
_NUM_STRICT = re.compile(r"^\(?-?\d{1,3}(?:[.,]\d{3})+\)?$|^\(?-?\d+\)?$")
_DATE = re.compile(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$|^\d{4}$")   # dates / years are not money cells
_OK_PUNCT = set(".,;:()-/%&'\"+–—_|[]…°“”‘’!?*#=<>")


def has_letter(s: str) -> bool:
    return any(ch.isalpha() for ch in s)


def digit_runs(s: str) -> list[str]:
    return re.findall(r"\d+", s or "")


def _strip_tone(w: str) -> str:
    d = unicodedata.normalize("NFD", w.lower())
    return unicodedata.normalize("NFC", "".join(c for c in d if c not in _TONES))


def vi_word_stats(text: str) -> tuple[int, int]:
    """(words checked, words shaped like a valid Vietnamese syllable). Skips ALL-CAPS / digit / 1-letter words."""
    tot = ok = 0
    for w in re.findall(r"[^\W\d_]+", text or ""):
        if len(w) <= 1 or w.isupper():
            continue
        tot += 1
        ok += bool(_VI_SYL.match(_strip_tone(w)))
    return tot, ok


def garbage_chars(text: str) -> int:
    return sum(1 for ch in text or "" if not (ch.isalnum() or ch.isspace() or ch in _OK_PUNCT))


def _lev(a, b) -> int:
    if _Levenshtein is not None:
        return _Levenshtein.distance(a, b)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(pred: str, ref: str) -> float:
    return _lev(pred, ref) / max(1, len(ref))


def wer(pred: str, ref: str) -> float:
    return _lev(pred.split(), ref.split()) / max(1, len(ref.split()))


def _norm_ws(s: str) -> str:
    return " ".join(s.split())


def text_counts(texts: list[str]) -> dict:
    """Raw counts (summable; ratios are computed on the totals)."""
    c = Counter()
    for t in texts:
        w, ok = vi_word_stats(t)
        c["words"] += w
        c["words_ok"] += ok
        c["chars"] += len(t)
        c["garbage"] += garbage_chars(t)
    return dict(c)


def table_counts(cells: list[dict]) -> dict:
    c = Counter()
    c["cells"] = len(cells)
    for cell in cells:
        t = (cell.get("text") or "").strip()
        if not t:
            c["empty"] += 1
        elif not has_letter(t) and any(ch.isdigit() for ch in t) and not _DATE.match(t):
            c["num"] += 1
            c["num_ok"] += bool(_NUM_STRICT.match(t.replace(" ", "")))
    for k, v in text_counts([cell.get("text") or "" for cell in cells if has_letter(cell.get("text") or "")]).items():
        c[k] += v
    return dict(c)


def teds_pair(pred: list[dict], ref: list[dict]) -> dict:
    if not HAVE_TEDS:
        return {}
    return {"teds_struct": teds_eval.teds_score(pred, ref, content=False),
            "teds": teds_eval.teds_score(pred, ref, content=True)}


def sort_outside(items: list[dict]) -> list[dict]:
    def key(it):
        b = it.get("bbox") or [0, 0, 0, 0]
        return (round(((b[1] + b[3]) / 2) / ROW_GAP), b[0])
    return sorted(items, key=key)


def outside_text(items: list[dict]) -> str:
    return _norm_ws(" ".join((it.get("text") or "") for it in sort_outside(items)))


def score_page(tables: dict[str, list[dict]], outside: list[dict], *, before=None,
               gt_tables: Path | None = None, gt_text: Path | None = None, stem: str = "") -> dict:
    """tables: {file_name: cells}. before: {tables, outside_items} of the version BEFORE the LLM (for comparison)."""
    res = {"tables": {}, "outside": {}}
    for name, cells in tables.items():
        r = {"counts": table_counts(cells)}
        if gt_tables and (gt_tables / name).exists():
            r.update(teds_pair(cells, teds_eval.load_cells(gt_tables / name)) if HAVE_TEDS else {})
        if before and name in before["tables"]:
            ref = before["tables"][name]
            sc = teds_pair(cells, ref)
            if sc:
                r["teds_struct_vs_before"], r["teds_vs_before"] = sc["teds_struct"], sc["teds"]
            r["numbers_unchanged"] = all(
                digit_runs(a.get("text")) == digit_runs(b.get("text")) for a, b in zip(
                    sorted(cells, key=lambda x: tuple(x["position"])),
                    sorted(ref, key=lambda x: tuple(x["position"]))))
        res["tables"][name] = r
    txt = outside_text(outside)
    o = {"counts": text_counts([it.get("text") or "" for it in outside]), "n_items": len(outside)}
    if gt_text and (gt_text / f"{stem}.txt").exists():
        ref = _norm_ws((gt_text / f"{stem}.txt").read_text(encoding="utf-8"))
        o["cer"], o["wer"] = cer(txt, ref), wer(txt, ref)
    if before is not None:
        b = outside_text(before["outside_items"])
        o["cer_vs_before"] = cer(txt, b)
        o["numbers_unchanged"] = digit_runs(txt) == digit_runs(b)
    res["outside"] = o
    return res


def _sum_counts(dicts):
    c = Counter()
    for d in dicts:
        c.update(d)
    return c


def _ratio(a, b):
    return round(a / b, 4) if b else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def aggregate(page_scores: dict) -> dict:
    """Combine the scores of every page into one metrics dict."""
    tabs = [t for p in page_scores.values() for t in p["tables"].values()]
    outs = [p["outside"] for p in page_scores.values() if p["outside"]]
    tc = _sum_counts(t["counts"] for t in tabs)
    oc = _sum_counts(o["counts"] for o in outs)
    out = {
        "n_pages": len(page_scores), "n_tables": len(tabs), "n_outside_items": sum(o.get("n_items", 0) for o in outs),
        "table_vi_word_ok": _ratio(tc["words_ok"], tc["words"]),
        "table_num_format_ok": _ratio(tc["num_ok"], tc["num"]),
        "table_garbage_char": _ratio(tc["garbage"], tc["chars"]),
        "table_empty_cell": _ratio(tc["empty"], tc["cells"]),
        "outside_vi_word_ok": _ratio(oc["words_ok"], oc["words"]),
        "outside_garbage_char": _ratio(oc["garbage"], oc["chars"]),
        "teds_struct_gt": _mean(t.get("teds_struct") for t in tabs),
        "teds_gt": _mean(t.get("teds") for t in tabs),
        "outside_cer_gt": _mean(o.get("cer") for o in outs),
        "outside_wer_gt": _mean(o.get("wer") for o in outs),
        "teds_struct_vs_before": _mean(t.get("teds_struct_vs_before") for t in tabs),
        "teds_vs_before": _mean(t.get("teds_vs_before") for t in tabs),
        "outside_cer_vs_before": _mean(o.get("cer_vs_before") for o in outs),
    }
    checks = [t["numbers_unchanged"] for t in tabs if "numbers_unchanged" in t] + \
             [o["numbers_unchanged"] for o in outs if "numbers_unchanged" in o]
    if checks:
        out["numbers_unchanged_pct"] = round(100 * sum(checks) / len(checks), 2)
    return {k: v for k, v in out.items() if v is not None}


# ─── 2. LLM FIX (tables: text only, digits locked | outside text: free, digits kept) ──
TABLE_SYSTEM = load_prompt("step8_table_system.txt")

OUTSIDE_SYSTEM = load_prompt("step8_outside_system.txt")

VISION_NOTE = load_prompt("step8_vision_note.txt")   # appended to the user message when an image is sent


def accept_edit(old: str, new, min_sim: float = 0.55):
    """(final_text, reason). Accept an edit only if the digits are unchanged and the change is not too big."""
    if not isinstance(new, str):
        return old, "bad_type"
    new = new.strip()
    if new == old.strip():
        return old, "unchanged"
    if not new:
        return old, "empty"
    if digit_runs(new) != digit_runs(old):
        return old, "digits_changed"
    if SequenceMatcher(None, old, new).ratio() < min_sim:
        return old, "too_different"
    return new, "edited"


def _as_map(obj, key: str) -> dict:
    m = obj.get(key, obj) if isinstance(obj, dict) else obj
    if isinstance(m, list):
        m = {str(x.get("id")): x.get("text") for x in m if isinstance(x, dict)}
    return {str(k): v for k, v in (m or {}).items()} if isinstance(m, dict) else {}


def llm_fix(llm, system, key, rows, images, chunk, stats, kind):
    """rows: list[dict(id, text, ...)] -> ({id: new_or_old_text}, {id: verdict}). Any LLM error keeps the original."""
    result = {}
    for s in range(0, len(rows), chunk):
        part = rows[s:s + chunk]
        user = "\n".join(json.dumps(r, ensure_ascii=False) for r in part) + (VISION_NOTE if images else "")
        stats["sent_" + kind] += len(part)
        try:
            ans = _as_map(llm.chat_json(system, user, images=images or None), key)
        except LLMFatal:
            raise
        except Exception as e:                                         # LLMError, JSON, network...
            stats["llm_errors"] += 1
            stats["last_error"] = str(e)[:200]
            ans = {}
        for r in part:
            if r["id"] not in ans:
                if ans:
                    stats["missing_id"] += 1
                result[r["id"]] = (r["text"], "missing" if ans else "llm_error")
                continue
            result[r["id"]] = accept_edit(r["text"], ans[r["id"]])
    for _, (_, why) in result.items():
        stats["verdict_" + why] += 1
    return {k: v[0] for k, v in result.items()}, {k: v[1] for k, v in result.items()}


def image_bytes(path: Path | None, max_side: int = 1600) -> bytes | None:
    if not path or not path.exists():
        return None
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def fix_page(stem, page_data, llm, vision, crops_dir, images_dir, chunk, stats, log):
    """-> (tables_fixed {file: cells}, outside_fixed [items])."""
    tables_fixed = {}
    for name, cells in page_data["tables"].items():
        new_cells = [dict(c) for c in cells]
        rows = [{"id": str(i), "row": c["position"][0], "col": c["position"][1], "text": c.get("text") or ""}
                for i, c in enumerate(cells) if has_letter(c.get("text") or "")]
        if rows:
            imgs = [b for b in [image_bytes(find_image(crops_dir, Path(name).stem))] if b] if vision else []
            fixed, why = llm_fix(llm, TABLE_SYSTEM, "cells", rows, imgs, chunk, stats, "cells")
            for i, c in enumerate(new_cells):
                if why.get(str(i)) == "edited":
                    c["text_before_llm"], c["text"] = c.get("text", ""), fixed[str(i)]
                    log.append({"page": stem, "table": name, "cell": i, "before": c["text_before_llm"],
                                "after": c["text"]})
        stats["tables"] += 1
        tables_fixed[name] = new_cells

    items = [dict(it) for it in page_data["outside"]]
    rows = [{"id": str(i), "text": it.get("text") or ""} for i, it in enumerate(items)
            if has_letter(it.get("text") or "")]
    if rows:
        imgs = [b for b in [image_bytes(find_image(images_dir, stem), 1800)] if b] if vision else []
        fixed, why = llm_fix(llm, OUTSIDE_SYSTEM, "items", rows, imgs, chunk, stats, "outside")
        for i, it in enumerate(items):
            if why.get(str(i)) == "edited":
                it["text_before_llm"], it["text"] = it.get("text", ""), fixed[str(i)]
                log.append({"page": stem, "outside": i, "before": it["text_before_llm"], "after": it["text"]})
    return tables_fixed, items


# ─── 3. MERGE -> MARKDOWN ────────────────────────────────────────────────────
def build_page_md(tables: dict[str, list[dict]], outside: list[dict], page_width: int,
                  table_y: dict[str, float] | None = None, override: dict[str, str] | None = None) -> str:
    """Interleave outside text and tables by y.
    table_y: {table_file: y_on_page}. Missing -> y of the cells (only right if cells use page coordinates).
    override: {table_file: replacement markdown}; "" drops the table."""
    table_y = table_y or {}
    override = override or {}
    tinfo = sorted(((table_y.get(n, s7._get_table_bbox_from_cells(c)[0]), n, c) for n, c in tables.items() if c),
                   key=lambda t: t[0])
    segs = [[] for _ in range(len(tinfo) + 1)]
    for it in outside:
        b = it.get("bbox") or [0, 0, 0, 0]
        y = (b[1] + b[3]) / 2
        segs[sum(1 for t in tinfo if y >= t[0])].append(it)
    parts = []
    for i in range(len(tinfo) + 1):
        txt = s7._format_outside_text(segs[i], page_width)
        if txt:
            parts.append(txt.replace("\n", "  \n"))
        if i < len(tinfo):
            name = tinfo[i][1]
            if name in override:
                parts.append(override[name])
            else:
                parts.append(f"<!-- table: {name} -->\n" + s7._cells_to_markdown(tinfo[i][2], True))
    return "\n\n".join(p for p in parts if p).strip()


def merge_documents(page_md: dict[str, str]) -> dict[str, str]:
    docs = defaultdict(list)
    for stem, md in page_md.items():
        m = DOC_RE.match(stem)
        docs[m.group(1) if m else stem].append((int(m.group(2)) if m else 0, md))
    return {d: "\n\n".join(f"<!-- page {p} -->\n\n{md}" for p, md in sorted(v)) for d, v in docs.items()}


# ─── 4. ORCHESTRATION ────────────────────────────────────────────────────────
def collect_pages(cells_dir: Path, outside_dir: Path | None, yolo_dir: Path | None = None) -> dict:
    """Table cells use CROP coordinates (y starts at 0) while outside text uses PAGE coordinates. To interleave
    them in reading order we need each table's y on the page: taken from the YOLO bbox
    (04_yolo_detect/<page>.json); table n <-> file <page>_table_<n>.json (same as step 6)."""
    pages = defaultdict(lambda: {"tables": {}, "outside": [], "table_y": {}})
    for f in sorted(cells_dir.glob("*.json")):
        if "_no_tables" in f.stem:
            continue
        src = f.stem[:f.stem.rfind("_table_")] if "_table_" in f.stem else f.stem
        d = load_json(f)
        cells = d.get("cells", d) if isinstance(d, dict) else d
        if cells:
            pages[src]["tables"][f.name] = cells
            m = re.search(r"_table_(\d+)$", f.stem)
            yf = (yolo_dir / f"{src}.json") if (yolo_dir and m) else None
            if yf and yf.exists():
                tb = load_json(yf).get("tables", [])
                if int(m.group(1)) < len(tb):
                    pages[src]["table_y"][f.name] = tb[int(m.group(1))]["bbox"][1]
    if outside_dir and outside_dir.exists():
        for f in sorted(outside_dir.glob("*_outside.json")):
            pages[f.stem[:-len("_outside")]]["outside"] = load_json(f).get("ocr", [])
    return {k: pages[k] for k in sorted(pages)}


def load_models(path: Path, wanted: list[str] | None) -> list[dict]:
    models = [m for m in load_json(path) if not m.get("disabled")]
    if wanted:
        models = [m for m in models if m["name"] in wanted]
        missing = set(wanted) - {m["name"] for m in models}
        if missing:
            sys.exit(f"Model(s) {sorted(missing)} not found in {path}")
    return models


def default_model_names(models_config: Path) -> list[str]:
    """Models used when --models is not given: those with "default": true, otherwise the first one."""
    models = [m for m in load_json(models_config) if not m.get("disabled")]
    chosen = [m["name"] for m in models if m.get("default")]
    return chosen or ([models[0]["name"]] if models else [])


def _api_key(cfg: dict) -> str | None:
    return cfg.get("api_key") or (os.environ.get(cfg["api_key_env"]) if cfg.get("api_key_env") else None)


def models_missing_keys(models_config: Path, names: list[str]) -> list[str]:
    """Names (among `names`) of models whose API key is not set in the environment."""
    return [m["name"] for m in load_models(models_config, names) if not _api_key(m) and not m.get("no_key")]


def default_llm_factory(cfg: dict, cache_dir: Path):
    key = _api_key(cfg)
    if not key and not cfg.get("no_key"):
        raise LLMFatal(f"Model '{cfg['name']}': missing API key (environment variable {cfg.get('api_key_env')})")
    return LLM(cfg["base_url"], cfg["model"], key, reasoning_effort=cfg.get("reasoning_effort") or None,
               reasoning_style=cfg.get("reasoning_style", "openai"), max_tokens=cfg.get("max_tokens", 8000),
               max_retries=cfg.get("max_retries", 6), sleep=cfg.get("sleep", 1.0), cache_dir=cache_dir)


def _page_width(images_dir, stem):
    p = find_image(images_dir, stem)
    return s7._get_page_width(p) if p else 2480


def _fmt(v):
    return "-" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


METRIC_LABELS = [
    ("teds_struct_gt", "TEDS-Struct vs GT ↑"), ("teds_gt", "TEDS vs GT ↑"),
    ("outside_cer_gt", "Outside text CER vs GT ↓"), ("outside_wer_gt", "Outside text WER vs GT ↓"),
    ("table_vi_word_ok", "Tables: valid Vietnamese words ↑"), ("table_num_format_ok", "Tables: well-formed numbers ↑"),
    ("table_garbage_char", "Tables: garbage chars ↓"), ("outside_vi_word_ok", "Outside: valid Vietnamese words ↑"),
    ("outside_garbage_char", "Outside: garbage chars ↓"),
    ("teds_struct_vs_before", "TEDS-Struct vs before LLM (must be 1) ↑"),
    ("teds_vs_before", "TEDS vs before LLM"), ("outside_cer_vs_before", "Outside CER vs before LLM"),
    ("numbers_unchanged_pct", "% cells/pages with unchanged numbers (must be 100)"),
]


def write_report(out_dir: Path, before: dict, results: dict):
    names = list(results)
    lines = ["# Model comparison - Step 8", "",
             f"Pages: {before.get('n_pages')} | tables: {before.get('n_tables')} | "
             f"outside text lines: {before.get('n_outside_items')}", "",
             "| Metric | Before LLM | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for k, label in METRIC_LABELS:
        vals = [before.get(k)] + [results[n]["after"].get(k) for n in names]
        if all(v is None for v in vals):
            continue
        lines.append(f"| {label} | " + " | ".join(_fmt(v) for v in vals) + " |")
    lines += ["", "## LLM statistics", "",
              "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    keys = ["calls", "cached", "sent_cells", "sent_outside", "verdict_edited", "verdict_unchanged",
            "verdict_digits_changed", "verdict_too_different", "verdict_empty", "verdict_missing",
            "verdict_llm_error", "llm_errors"]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(str(results[n]["stats"].get(k, 0)) for n in names) + " |")
    lines += ["", "Note: ↑ higher is better, ↓ lower is better. 'vs GT' metrics only appear with "
              "--gt-tables / --gt-text. The other metrics are intrinsic (no ground truth needed) and only relative; "
              "'TEDS vs before LLM' measures how much the LLM changed the tables, not correctness."]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    save_json({"before": before, "models": results}, out_dir / "report.json")
    print("\n".join(lines))


def _write_pages(page_md: dict[str, str], folder: Path) -> dict[str, str]:
    """Write <page>.md into folder/md_pages and the merged <doc>.md into folder/md. -> merged documents."""
    for sub in ("md_pages", "md"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    for stem, md in page_md.items():
        (folder / "md_pages" / f"{stem}.md").write_text(md, encoding="utf-8")
    docs = merge_documents(page_md)
    for doc, md in docs.items():
        (folder / "md" / f"{doc}.md").write_text(md, encoding="utf-8")
    return docs


def run(cells_dir: Path, outside_dir: Path | None, images_dir: Path | None, crops_dir: Path | None,
        out_dir: Path, models_config: Path | None = None, models: list[str] | None = None,
        gt_tables: Path | None = None, gt_text: Path | None = None, score_only: bool = False,
        chunk: int = 40, max_pages: int = 0, llm_factory=None, model_cfgs: list[dict] | None = None,
        yolo_dir: Path | None = None, no_llm: bool = False, final_dir: Path | None = None,
        pages_filter: list[str] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = collect_pages(cells_dir, outside_dir, yolo_dir)
    if yolo_dir is None or not yolo_dir.exists():
        print("WARNING: no --yolo (04_yolo_detect): tables and outside text will be in the WRONG order, "
              "because cells use crop coordinates and outside text uses page coordinates.")
    if pages_filter:
        missing = [p for p in pages_filter if p not in pages]
        if missing:
            print(f"WARNING: page(s) {missing} not found (names must match EXACTLY, e.g. FPT_Q1_2025_5)")
        pages = {k: v for k, v in pages.items() if k in set(pages_filter)}
    if max_pages:
        pages = dict(list(pages.items())[:max_pages])
    if not pages:
        print(f"No pages in {cells_dir}")
        return {"success": 0, "error": 0, "skipped": 0}
    if gt_tables and not HAVE_TEDS:
        print("WARNING: apted is missing -> TEDS not computed (pip install apted)")

    # webapp/app.py detects step 8 progress from the "[n/3]" markers below
    print(f"[1/3] Scoring BEFORE the LLM: {len(pages)} pages ...")
    before_pages = {s: score_page(d["tables"], d["outside"], gt_tables=gt_tables, gt_text=gt_text, stem=s)
                    for s, d in pages.items()}
    before = aggregate(before_pages)
    save_json({"aggregate": before, "pages": before_pages}, out_dir / "scores_before.json")
    # ORIGINAL markdown (no LLM): always written, so a complete report exists even without an LLM
    orig_page_md = {}
    for stem, d in pages.items():
        md = build_page_md(d["tables"], d["outside"], _page_width(images_dir, stem), d.get("table_y"))
        if md:
            orig_page_md[stem] = md
    orig_docs = _write_pages(orig_page_md, out_dir / "original")
    final_docs, final_source = orig_docs, "original"

    def _write_final():
        if final_dir is not None:
            final_dir.mkdir(parents=True, exist_ok=True)
            for doc, md in final_docs.items():
                (final_dir / f"{doc}.md").write_text(md, encoding="utf-8")

    if score_only or no_llm:
        _write_final()
        if no_llm:
            print("  (no LLM: the complete markdown is built from the original OCR)")
        else:
            print(json.dumps(before, ensure_ascii=False, indent=2))
        return {"success": len(pages), "error": 0, "skipped": 0, "before": before,
                "final_source": final_source, "documents": len(final_docs)}

    cfgs = model_cfgs if model_cfgs is not None else load_models(models_config, models)
    results, ok_pages, err = {}, 0, 0
    for mi, cfg in enumerate(cfgs, 1):
        name = cfg["name"]
        mdir = out_dir / name
        for sub in ("cells", "outside"):
            (mdir / sub).mkdir(parents=True, exist_ok=True)
        try:
            llm = llm_factory(cfg) if llm_factory else default_llm_factory(cfg, mdir / "_llm_cache")
        except LLMFatal as e:
            print(f"  CONFIG ERROR for model {name}: {e}\n  -> skipping this model")
            err += 1
            continue
        stats, edit_log, after_pages, page_md = Counter(), [], {}, {}
        print(f"[2/3] Model {mi}/{len(cfgs)}: {name} ({'vision' if cfg.get('vision') else 'text'})")
        for stem, d in pages.items():
            try:
                t_fixed, o_fixed = fix_page(stem, d, llm, bool(cfg.get("vision")), crops_dir, images_dir,
                                            chunk, stats, edit_log)
            except LLMFatal as e:
                print(f"  CONFIG ERROR for model {name}: {e}\n  -> skipping this model")
                err += 1
                break
            for fname, cells in t_fixed.items():
                save_json({"cells": cells}, mdir / "cells" / fname)
            save_json({"ocr": o_fixed}, mdir / "outside" / f"{stem}_outside.json")
            after_pages[stem] = score_page(
                t_fixed, o_fixed, before={"tables": d["tables"], "outside_items": d["outside"]},
                gt_tables=gt_tables, gt_text=gt_text, stem=stem)
            md = build_page_md(t_fixed, o_fixed, _page_width(images_dir, stem), d.get("table_y"))
            if md:
                page_md[stem] = md
            ok_pages += 1
        else:
            model_docs = _write_pages(page_md, mdir)
            if final_source == "original" and model_docs:
                final_docs, final_source = model_docs, name
            stats["calls"], stats["cached"] = llm.n_calls, llm.n_cached
            after = aggregate(after_pages)
            save_json({"aggregate": after, "pages": after_pages}, mdir / "scores_after.json")
            with open(mdir / "edits_log.jsonl", "w", encoding="utf-8") as f:
                for e in edit_log:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            results[name] = {"after": after, "stats": dict(stats)}
    print("[3/3] Comparison report")
    if results:
        write_report(out_dir, before, results)
    _write_final()
    return {"success": ok_pages, "error": err, "skipped": 0,
            "final_source": final_source, "documents": len(final_docs)}


def main():
    ap = argparse.ArgumentParser(description="Step 8: score -> LLM fix -> score again -> merge markdown")
    ap.add_argument("--cells", required=True, type=Path)
    ap.add_argument("--outside", type=Path)
    ap.add_argument("--images", type=Path, help="original page images (pipeline_input)")
    ap.add_argument("--crops", type=Path, help="04_table_crops (for vision models)")
    ap.add_argument("--yolo", type=Path, help="04_yolo_detect (table position on the page, for correct ordering)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models-config", type=Path, default=LLM_MODELS_JSON)
    ap.add_argument("--models", nargs="+", help="only run these models (by 'name'); default: all")
    ap.add_argument("--gt-tables", type=Path, help="ground-truth table JSON folder (same file names as cells)")
    ap.add_argument("--gt-text", type=Path, help="ground-truth <page>.txt folder for outside text")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="no LLM: score + build markdown from the original OCR")
    ap.add_argument("--pages", nargs="+", default=None,
                    help="only these pages (exact names, e.g. FPT_Q1_2025_5 FPT_Q1_2025_6)")
    ap.add_argument("--final-dir", type=Path, help="folder for the final complete markdown files")
    ap.add_argument("--chunk", type=int, default=40, help="cells/lines per LLM call")
    ap.add_argument("--max-pages", type=int, default=0)
    a = ap.parse_args()
    run(a.cells, a.outside, a.images, a.crops, a.out, a.models_config, a.models,
        a.gt_tables, a.gt_text, a.score_only, a.chunk, a.max_pages, yolo_dir=a.yolo,
        no_llm=a.no_llm, final_dir=a.final_dir, pages_filter=a.pages)


if __name__ == "__main__":
    main()
