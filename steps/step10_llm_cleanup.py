"""
step10_llm_cleanup.py - Step 10 (optional): clean the numbers of the three core statements.

Reads the step 9 JSON. For each table:
  0) If step 6 stored "items" (OCR lines + coordinates): rebuild rows from the Y COORDINATES
     (most accurate, no LLM). This is the default "geometry" mode; 1-2 below are the fallback.
  1) RULES detect the column roles (code / name / note / values) and split merged rows ("111\\n112")
     when the line counts of the columns agree. Numbers are copied straight from the source cells.
  2) LLM (OpenAI-compatible API) handles ONLY the ambiguous rows the rules could not split.
Then plain code (no LLM) checks:
  - every number the LLM returns must match a number in the source cell EXACTLY (no invented/cut digits)
  - accounting identities: 270 = 100 + 200, 440 = 300 + 400, ...
Each output row has "src": "y" | "rule" | "llm". Writes <name>_clean.json per report.
LLM answers are cached in <out>/_llm_cache, so re-runs do not spend quota.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import difflib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from utils.common import REFERENCE_CSV, cells_to_grid, load_json
from utils.llm_client import PROVIDERS, LLMError, LLMFatal, build_llm
from utils.prompts import load_prompt

STATEMENT_CODE = {
    "BẢNG CÂN ĐỐI KẾ TOÁN": "BALANCE_SHEET",
    "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH": "INCOME_STATEMENT",
    "BÁO CÁO LƯU CHUYỂN TIỀN TỆ": "CASH_FLOW",
}


# Accounting identities (Circular 200/202): target code -> alternative formulas.
# A formula is a list of (sign, code); matching any one of them passes. Add a line here to add a check.
def _rng(a, b):
    return [(+1, f"{i:02d}" if i < 10 else str(i)) for i in range(a, b + 1)]


CHECKS = {
    "BALANCE_SHEET": {
        "270": [[(+1, "100"), (+1, "200")]],
        "440": [[(+1, "300"), (+1, "400")]],
        "100": [[(+1, c) for c in ("110", "120", "130", "140", "150")]],
        "200": [[(+1, c) for c in ("210", "220", "230", "240", "250", "260")]],
        "300": [[(+1, "310"), (+1, "330")]],
        "400": [[(+1, "410"), (+1, "430")]],
        "110": [[(+1, "111"), (+1, "112")]],
        "140": [[(+1, "141"), (+1, "149")]],
    },
    "INCOME_STATEMENT": {
        "10": [[(+1, "01"), (-1, "02")]],
        "20": [[(+1, "10"), (-1, "11")]],
        # consolidated (24 = share of associates/JVs, 25 = selling, 26 = G&A) or separate statements
        "30": [[(+1, "20"), (+1, "21"), (-1, "22"), (+1, "24"), (-1, "25"), (-1, "26")],
               [(+1, "20"), (+1, "21"), (-1, "22"), (-1, "24"), (-1, "25")]],
        "40": [[(+1, "31"), (-1, "32")]],
        "50": [[(+1, "30"), (+1, "40")]],
        "60": [[(+1, "50"), (-1, "51"), (-1, "52")]],
    },
    "CASH_FLOW": {
        "08": [_rng(1, 7)],
        "20": [[(+1, "08")] + _rng(9, 17)],
        "30": [_rng(21, 27)],
        "40": [_rng(31, 36)],
        "50": [[(+1, "20"), (+1, "30"), (+1, "40")]],
        "70": [[(+1, "50"), (+1, "60"), (+1, "61")]],
    },
}
# Income statement: expenses may be printed positive or negative (in parentheses) -> try both sign styles
ABS_FOR_MINUS = {"INCOME_STATEMENT"}
# Pairs that must always be equal (total assets = total resources)
TWINS = {"BALANCE_SHEET": [("270", "440")]}

# ─── PROMPT (the LLM only receives the ambiguous rows) ───────────────────────
SYSTEM_PROMPT = load_prompt("step10_rows_system.txt")

HEADER_ROWS_MAX = 3   # at most this many leading rows are treated as column headers


def build_user_prompt(statement_name, title, roles, header_rows, body_rows, reference_lines=None):
    parts = [f"STATEMENT: {statement_name}", f"TABLE TITLE: {title}",
             "ROLES: " + json.dumps(roles, ensure_ascii=False)]
    if reference_lines:
        parts.append("REFERENCE codes (use ONLY to fill a missing code when the name clearly matches):")
        parts.append("\n".join(reference_lines))
    parts.append("HEADER_ROWS:")
    parts.append("\n".join(json.dumps(r, ensure_ascii=False) for r in header_rows))
    parts.append("BODY_ROWS:")
    parts.append("\n".join(json.dumps(_rowview(r), ensure_ascii=False) for r in body_rows))
    return "\n".join(parts)


def _rowview(row):
    """[idx, 'a\nb', 'c'] -> [idx, ['a','b'], 'c']  (multi-line cells become a list of lines)."""
    return [row[0]] + [[l.strip() for l in c.split("\n") if l.strip()] if "\n" in c else c
                       for c in row[1:]]


# ─── CODES / NUMBERS ─────────────────────────────────────────────────────────
CODE_RE = re.compile(r"\d{2,3}[a-z]?")          # code, may carry a letter: 421a, 421b
_TAG = re.compile(r"</?[a-zA-Z]+>")
_NUMERIC_CELL = re.compile(r"^[\d.,()\-]{2,}$")
_NUM_LINE = re.compile(r"^\(?-?[\d.,]+\)?$")
_GOOD_NUM = re.compile(r"^\(?-?\d{1,3}(\.\d{3})*\)?$")
_DASHES = ("-", "–", "—")


def norm_code(text):
    """'<i>421a</i>' | '421B' | '44 0' -> '421a' | '421b' | '440'; anything else -> None."""
    c = re.sub(r"[^0-9a-z]", "", _TAG.sub("", str(text or "")).lower())
    return c if CODE_RE.fullmatch(c) else None


def parse_number(v):
    """'1.234.567' | '(1.234)' | '-1234' | 1234 -> int ; '-' | '' | None -> None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(round(v))
    s = str(v).strip()
    if s in ("", *_DASHES, "null", "None"):
        return None
    neg = s.startswith("(") and s.endswith(")") or s.startswith("-") or s.startswith("−")
    d = re.sub(r"\D", "", s)
    if not d:
        return None
    n = int(d)
    return -n if neg else n


def digits_of(s):
    return re.sub(r"\D", "", str(s))


def number_tokens(text):
    """Numbers (digits only) that appear whole in a cell: '1.234.567 (89)' -> {'1234567','89'}."""
    return {digits_of(t) for t in re.findall(r"\d[\d.,]*", text or "")}


def split_header_body(grid):
    """-> (header_rows, body_rows); each row = [row_index, *cells].
    Header rows = leading rows without any numeric/code cell (at most HEADER_ROWS_MAX)."""
    rows = [[i] + r for i, r in enumerate(grid) if any(x.strip() for x in r)]
    n_head = 0
    while (n_head < min(HEADER_ROWS_MAX, len(rows))
           and not any(_NUMERIC_CELL.match(x.strip()) for x in rows[n_head][1:])):
        n_head += 1
    return rows[:n_head], rows[n_head:]


# ─── COLUMN ROLES + RULE-BASED ROW SPLITTING (no LLM) ────────────────────────
def _lines(cell):
    return [l.strip() for l in (cell or "").split("\n") if l.strip()]


def detect_roles(grid):
    """-> {"code": idx|None, "name": idx, "note": idx|None, "values": [idx,...]} from column CONTENT."""
    n_cols = max((len(r) for r in grid), default=0)
    cols = [[l for r in grid for l in _lines(r[c] if c < len(r) else "")] for c in range(n_cols)]

    def frac(lines, pred):
        return sum(1 for l in lines if pred(l)) / len(lines) if lines else 0.0

    is_code = lambda l: bool(CODE_RE.fullmatch(l.lower()))
    is_val = lambda l: l in _DASHES or (bool(_NUM_LINE.match(l)) and len(digits_of(l)) >= 4)
    code = None
    best = 0.5
    for c, ls in enumerate(cols):
        f = frac(ls, is_code)
        if len(ls) >= 3 and f >= best:
            code, best = c, f
    values = [c for c, ls in enumerate(cols) if c != code and len(ls) >= 3 and frac(ls, is_val) >= 0.5]
    rest = [c for c in range(n_cols) if c != code and c not in values and cols[c]]
    name = max(rest, key=lambda c: sum(len(re.sub(r"[\d\W]", "", l)) for l in cols[c]), default=None)
    note = next((c for c in rest if c != name), None)
    return {"code": code, "name": name, "note": note, "values": values}


_NEW_NAME = re.compile(r"^(\d+[.)]|[IVXL]+\.|[A-ZĐ]\.|[-–•+]|\(?[a-z]\)|\d+\.\d+)\s*|^[A-ZÀ-Ỹ]")


def group_name_lines(lines, n):
    """Join wrapped name lines into exactly n names; None if that cannot be done reliably."""
    groups = []
    for l in lines:
        if not groups or _NEW_NAME.match(l):
            groups.append(l)
        else:
            groups[-1] += " " + l
    return groups if len(groups) == n else None


def try_split_row(row, roles):
    """Split one grid row (possibly several logical rows merged in its cells) by rules.
    -> list[dict] when certain; None when ambiguous (sent to the LLM)."""
    cells = row[1:]
    get = lambda i: cells[i] if i is not None and i < len(cells) else ""
    code_l = _lines(get(roles["code"]))
    name_l = _lines(get(roles["name"]))
    val_l = [_lines(get(v)) for v in roles["values"]]
    counts = [len(x) for x in [code_l, name_l] + val_l if x]
    if not counts:
        return None
    if any(not (l in _DASHES or _NUM_LINE.match(l)) for vl in val_l for l in vl):   # value lines must be numbers
        return None
    if roles["code"] is not None and any(norm_code(l) is None for l in code_l):
        return None
    code_l = [norm_code(l) for l in code_l]
    n = Counter(counts).most_common(1)[0][0]
    if code_l and len(code_l) != n or any(vl and len(vl) != n for vl in val_l):
        return None
    if name_l and len(name_l) != n:
        name_l = group_name_lines(name_l, n) if len(name_l) > n else None
        if name_l is None:
            return None
    if not name_l and not code_l:
        return None
    note_raw = (get(roles["note"]) or "").split("\n") if roles["note"] is not None else []
    note_l = [x.strip() or None for x in note_raw] if len(note_raw) == n else [None] * n
    return [{"code": code_l[k] if code_l else None,
             "name": name_l[k] if name_l else "",
             "note": note_l[k],
             "values": [parse_number(vl[k]) if vl else None for vl in val_l],
             "src": "rule"} for k in range(n)]


def header_columns(header_rows, roles):
    cols = []
    for k, c in enumerate(roles["values"], 1):
        txt = " ".join(" ".join(_lines(r[1 + c])) for r in header_rows if 1 + c < len(r))
        cols.append(re.sub(r"\s+", " ", txt).strip() or f"col{k}")
    return cols


# ─── ROW REBUILD FROM Y COORDINATES (main path when step 6 stored "items") ───
#  - Names (name column) create one "anchor" per logical row; wrapped names are joined.
#  - Value / note columns are matched to anchors by y (after removing a constant offset).
#  - Code column: its y drifts linearly down the page relative to the names -> estimate (a, b), then match.
#  - Column roles come from the x of each OCR line (not from Table Transformer's merged cells).
def clean_text(t):
    return re.sub(r"\s+", " ", _TAG.sub("", t or "")).strip()


def col_ranges(cells):
    xs = {}
    for c in cells:
        if c["position"][3] == 1 and "bbox" in c:
            xs.setdefault(c["position"][1], []).append((c["bbox"][0], c["bbox"][2]))
    return {col: (statistics.median(a for a, _ in v), statistics.median(b for _, b in v))
            for col, v in xs.items()}


def col_of(cx, ranges):
    best, bd = None, 1e9
    for col, (x1, x2) in ranges.items():
        d = 0 if x1 <= cx <= x2 else min(abs(cx - x1), abs(cx - x2))
        if d < bd:
            best, bd = col, d
    return best


def collect_items(cells, ranges):
    out = []
    for c in cells:
        for it in c.get("items", []):
            b = it["bbox"]
            t = clean_text(it["text"])
            if not t:
                continue
            cx = (b[0] + b[2]) / 2
            out.append({"text": t, "cx": cx, "cy": (b[1] + b[3]) / 2, "col": col_of(cx, ranges)})
    return out


def _code_key(t):
    return norm_code(t) or ""


def dedupe(items, win=28, keyfn=None):
    """Merge duplicate OCR lines (Surya + Paddle reading the same number) in the same column: same digits, < win px apart."""
    items = sorted(items, key=lambda i: i["cy"])
    kf = keyfn or digits_of
    out = []
    for it in items:
        key = kf(it["text"])
        for o in out:
            if key and kf(o["text"]) == key and abs(it["cy"] - o["cy0"]) <= win:
                if _GOOD_NUM.match(it["text"]) and not _GOOD_NUM.match(o["text"]):
                    o["text"] = it["text"]
                o["n"] += 1
                break
        else:
            out.append({**it, "cy0": it["cy"], "n": 1})
    return out


def align(ya, yb, skip=45.0, max_d=40.0, spans=None):
    """Monotonic alignment of two sorted y sequences (edit-distance style). -> match[i] = j | None."""
    n, m = len(ya), len(yb)
    INF = 1e18
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    bk = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == j == 0:
                continue
            best, b = INF, None
            if i and dp[i - 1][j] + skip < best:
                best, b = dp[i - 1][j] + skip, "a"
            if j and dp[i][j - 1] + skip < best:
                best, b = dp[i][j - 1] + skip, "b"
            if i and j:
                d = (min(abs(yb[j - 1] - y) for y in spans[i - 1]) if spans
                     else abs(ya[i - 1] - yb[j - 1]))
                if d <= max_d and dp[i - 1][j - 1] + d < best:
                    best, b = dp[i - 1][j - 1] + d, "m"
            dp[i][j], bk[i][j] = best, b
    match = [None] * n
    i, j = n, m
    while i or j:
        b = bk[i][j]
        if b == "m":
            match[i - 1] = j - 1; i -= 1; j -= 1
        elif b == "a":
            i -= 1
        else:
            j -= 1
    return match


def _linfit(pairs):
    """Least-squares fit y_anchor = a*y_item + b."""
    n = len(pairs)
    if n < 3:
        return 1.0, (statistics.median(a - x for x, a in pairs) if pairs else 0.0)
    mx = sum(x for x, _ in pairs) / n
    my = sum(a for _, a in pairs) / n
    var = sum((x - mx) ** 2 for x, _ in pairs)
    if var < 1e-6:
        return 1.0, my - mx
    a = sum((x - mx) * (y - my) for x, y in pairs) / var
    return a, my - a * mx


def _nearest(A, v):
    """Distance from v to the closest value of the sorted list A."""
    k = bisect.bisect_left(A, v)
    return min(abs(v - A[t]) for t in (k - 1, k) if 0 <= t < len(A))


def fit_drift(anchor_y, ys, tol=14.0, edge=6):
    """Find y_anchor = a*y_item + b by trying every (first, last) pair and keeping the one that puts
    the most items on an anchor (deterministic RANSAC-like search)."""
    best = (-1, 1.0, 0.0)
    A = sorted(anchor_y)

    def inliers(a, b):
        return sum(_nearest(A, a * y + b) <= tol for y in ys)

    first_a, last_a = anchor_y[:edge], anchor_y[-edge:]
    first_y, last_y = ys[:edge], ys[-edge:]
    for ya1 in first_a:
        for ya2 in last_a:
            for y1 in first_y:
                for y2 in last_y:
                    if y2 - y1 < 50:
                        continue
                    a = (ya2 - ya1) / (y2 - y1)
                    if not 0.8 <= a <= 1.25:
                        continue
                    b = ya1 - a * y1
                    n = inliers(a, b)
                    if n > best[0]:
                        best = (n, a, b)
    return best[1], best[2]


def _best_y(y, fit, A):
    """The code column mixes two populations: lines whose y drifts (per `fit`) and lines with an exact y
    (usually Surya lines, e.g. with <b>/<i> tags). Pick whichever hypothesis lands closer to an anchor."""
    a, b = fit
    v = a * y + b
    return v if _nearest(A, v) <= _nearest(A, y) else y


def align_col(anchor_y, items, spans=None):
    """Code column: y drifts LINEARLY down the page relative to names (the two OCR sources use different
    scales) -> estimate (a, b); each item uses the corrected or raw y (better hypothesis); then align."""
    ys = [it["cy"] for it in items]
    n = len(anchor_y)
    if not ys or not n:
        return [None] * n
    if len(ys) < 3 or n < 3:
        return align(anchor_y, ys, max_d=40, spans=spans)
    A = sorted(anchor_y)

    def run(fit, max_d):
        v = [_best_y(y, fit, A) for y in ys]
        order = sorted(range(len(ys)), key=lambda j: v[j])      # correction may change the order
        m = align(anchor_y, [v[j] for j in order], max_d=max_d, spans=spans)
        return [None if k is None else order[k] for k in m]

    fit = fit_drift(anchor_y, ys)
    m = run(fit, 22)
    pairs = [(ys[j], anchor_y[i]) for i, j in enumerate(m) if j is not None]
    near = [(x, y) for x, y in pairs if abs(fit[0] * x + fit[1] - y) < abs(x - y)]
    if len(near) >= 3:
        m = run(_linfit(near), 18)
    return m


def align_col_const(anchor_y, items, spans=None):
    """Value/note column: no drift -> subtract the median y offset (two passes)."""
    ys = [it["cy"] for it in items]
    m = align(anchor_y, ys, max_d=40, spans=spans)
    ds = [ys[j] - anchor_y[i] for i, j in enumerate(m) if j is not None]
    if ds:
        off = statistics.median(ds)
        m = align(anchor_y, [y - off for y in ys], max_d=32, spans=spans)
    return m


# A name line continues the previous name when it starts lowercase (and is not "l." / "a)" numbering)
_CONTINUATION = re.compile(r"^[a-zà-ỹ](?![.)])")


def build_name_anchors(name_items, line_gap=18, wrap_max=75):
    its = sorted(name_items, key=lambda i: i["cy"])
    lines = []
    for it in its:
        if lines and abs(it["cy"] - lines[-1]["cy"]) <= line_gap:
            lines[-1]["parts"].append(it)
            lines[-1]["cy"] = sum(p["cy"] for p in lines[-1]["parts"]) / len(lines[-1]["parts"])
        else:
            lines.append({"cy": it["cy"], "parts": [it]})
    anchors = []
    for ln in lines:
        text = " ".join(p["text"] for p in sorted(ln["parts"], key=lambda p: p["cx"]))
        if anchors and _CONTINUATION.match(text) and ln["cy"] - anchors[-1]["last_cy"] < wrap_max:
            anchors[-1]["name"] += " " + text
            anchors[-1]["ys"].append(ln["cy"]); anchors[-1]["last_cy"] = ln["cy"]
        else:
            anchors.append({"name": text, "ys": [ln["cy"]], "last_cy": ln["cy"]})
    for a in anchors:
        a["cy"] = sum(a["ys"]) / len(a["ys"])
    return anchors


def rebuild_table(cells):
    grid = cells_to_grid(cells)
    roles = detect_roles(grid)
    ranges = col_ranges(cells)
    if roles["name"] is None or not roles["values"] or not ranges:
        return None
    items = collect_items(cells, ranges)
    by_col = {}
    for it in items:
        by_col.setdefault(it["col"], []).append(it)
    # header area: above the first code / value
    numeric_cols = ([roles["code"]] if roles["code"] is not None else []) + roles["values"]
    numeric_first = [i["cy"] for i in items
                     if i["col"] in numeric_cols and (norm_code(i["text"]) or _GOOD_NUM.match(i["text"]))]
    y_body = (min(numeric_first) - 40) if numeric_first else 0
    header = [i for i in items if i["cy"] < y_body]
    body_by_col = {c: dedupe([i for i in v if i["cy"] >= y_body],
                             keyfn=_code_key if c == roles["code"] else None) for c, v in by_col.items()}
    anchors = build_name_anchors(body_by_col.get(roles["name"], []))
    ay = [a["cy"] for a in anchors]
    spans = [a["ys"] + [a["cy"]] for a in anchors]   # wrapped name: any of its lines may match

    def match_col(col, drift=False):
        its = sorted(body_by_col.get(col, []), key=lambda i: i["cy"]) if col is not None else []
        fn = align_col if drift else align_col_const
        m = fn(ay, its, spans) if its and ay else [None] * len(ay)
        return its, m

    code_its, code_m = match_col(roles["code"], drift=True)
    note_its, note_m = match_col(roles["note"])
    val = [match_col(c) for c in roles["values"]]

    rows, used = [], {}
    for i, a in enumerate(anchors):
        def pick(its, m):
            j = m[i]
            if j is None:
                return None
            used.setdefault(id(its), set()).add(j)
            return its[j]["text"]
        rows.append({"code": norm_code(pick(code_its, code_m)),
                     "name": a["name"], "note": pick(note_its, note_m),
                     "values": [parse_number(pick(its, m)) for its, m in val],
                     "src": "y"})
    # items that matched no anchor -> orphans
    orphans = []
    for its, m, kind in [(code_its, code_m, "code")] + [(its, m, "val") for its, m in val]:
        u = used.get(id(its), set())
        matched = [its[j] for j in u]
        kf = _code_key if kind == "code" else digits_of
        for j, it in enumerate(its):
            if j in u:
                continue
            dup = any(kf(x["text"]) == kf(it["text"]) and abs(x["cy"] - it["cy"]) <= 80 for x in matched)
            if not dup:
                orphans.append((it["cy"], kind, it))
    columns = []
    for k, c in enumerate(roles["values"], 1):
        parts = sorted((i for i in header if i["col"] == c), key=lambda i: i["cy"])
        columns.append(re.sub(r"\s+", " ", " ".join(p["text"] for p in parts)).strip() or f"col{k}")
    for r in rows:
        m = re.search(r"\((\d{2,3})\s*=", r["name"])      # e.g. "(270 = 100 + 200)", "(70=50+60)"
        if m and r["code"] != m.group(1):
            r["code"] = m.group(1)
            r["flags"] = ["code_from_name"]
        elif roles["code"] is not None and not r["code"]:
            r["flags"] = ["no_code"]
    return {"rows": rows, "orphans": sorted(orphans, key=lambda o: o[0]), "roles": roles,
            "columns": columns, "n_anchor": len(anchors)}


# ─── NORMALISE LLM OUTPUT ────────────────────────────────────────────────────
def normalize_rows(llm_rows, n_val_cols, token_set, table_title, warnings):
    """Normalise rows returned by the LLM. Numbers must match a source number EXACTLY (not just contain it)."""
    out = []
    for r in llm_rows:
        if not isinstance(r, (list, tuple)) or len(r) < 2:
            warnings.append({"table": table_title, "issue": "row_malformed", "row": r})
            continue
        r = list(r) + [None] * max(0, 3 + n_val_cols - len(r))
        code = norm_code(r[0]) if r[0] not in (None, "") else None
        if code is None and re.search(r"\d", str(r[0] or "")):   # section letters ("A", "I") are dropped silently
            warnings.append({"table": table_title, "issue": "bad_code", "value": r[0]})
        note = str(r[2]).strip() if r[2] not in (None, "", "null") else None
        if len(r) > 3 + n_val_cols and any(x not in (None, "") for x in r[3 + n_val_cols:]):
            warnings.append({"table": table_title, "code": code, "issue": "extra_values_dropped"})
        flags, vals = [], []
        for v in r[3:3 + n_val_cols]:
            n = parse_number(v)
            vals.append(n)
            d = digits_of(abs(n)) if n is not None else ""
            if token_set is not None and n is not None and len(d) > 2 and d not in token_set:
                flags.append("unverified_number")
                warnings.append({"table": table_title, "code": code, "issue": "unverified_number", "value": v})
        out.append({"code": code, "name": str(r[1]).strip() if r[1] else "", "note": note,
                    "values": vals, "src": "llm", **({"flags": sorted(set(flags))} if flags else {})})
    return out


# ─── ACCOUNTING IDENTITY CHECKS ──────────────────────────────────────────────
def index_by_code(rows):
    """code -> (index, row). Duplicate codes: prefer the row with values (section headings usually have none)."""
    out = {}
    for i, r in enumerate(rows):
        c = r["code"]
        if not c:
            continue
        has = any(v is not None for v in r["values"])
        if c not in out or (has and not any(v is not None for v in out[c][1]["values"])):
            out[c] = (i, r)
    return out


def _tol(tv):
    return max(2, abs(tv) * 1e-5)


def _best_formula(statement_code, formulas, by_code, k, tv):
    """Evaluate every formula (and sign style) for column k -> {"computed","diff","missing"} closest to tv."""
    best = None
    for f in formulas:
        missing = [c for _, c in f if c not in by_code]
        for use_abs in ((False, True) if statement_code in ABS_FOR_MINUS else (False,)):
            total = 0
            for sgn, c in f:
                ent = by_code.get(c)
                v = (ent[1]["values"][k] if ent and k < len(ent[1]["values"]) else None) or 0
                total += sgn * (abs(v) if use_abs and sgn < 0 else v)
            diff = total - tv
            if best is None or abs(diff) < abs(best["diff"]):
                best = {"computed": total, "diff": diff, "missing": missing}
    return best


def _formula_diff(statement_code, formulas, by_code, k, tv):
    return _best_formula(statement_code, formulas, by_code, k, tv)["diff"]


def _value(by_code, code, k):
    vals = by_code[code][1]["values"]
    return vals[k] if k < len(vals) else None


def run_checks(statement_code, rows, columns):
    spec = CHECKS.get(statement_code, {})
    by_code = index_by_code(rows)
    results = []
    for target, formulas in spec.items():
        if target not in by_code:
            continue
        for k in range(len(columns)):
            tv = _value(by_code, target, k)
            if tv is None:
                continue
            best = _best_formula(statement_code, formulas, by_code, k, tv)
            status = "ok" if abs(best["diff"]) <= _tol(tv) else "mismatch"
            expr = " + ".join(("" if s > 0 else "- ") + c for s, c in formulas[0]).replace("+ -", "-")
            results.append({"column": columns[k] if k < len(columns) else k,
                            "check": f"{target} = {expr}", "expected": tv,
                            "computed": best["computed"], "diff": best["diff"],
                            "missing_components": best["missing"], "status": status})
    return results


# ─── ASSIGN / FIX CODES FROM ITEM NAMES (reference list data/tt200_reference.csv, no LLM) ──
#  Monotonic alignment (keeps the order) between rows and the reference list by name similarity; an OCR
#  code equal to the reference code earns a bonus, to break ties between repeated names ("- Nguyên giá"...).
def norm_name(s):
    s = unicodedata.normalize("NFC", str(s or "")).lower()
    s = re.sub(r"\(.*?\)", " ", s)                                   # "(270 = 100 + 200)"
    s = re.sub(r"^\s*(?:[ivxl]+\.|[a-zđ]\.|\d+[.)]?|[-–•+])\s+", "", s)  # leading numbering
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def repair_codes(rows, ref_pairs, match_thr=0.78, fix_thr=0.86, code_bonus=0.15, fix_existing=True):
    """Fix rows[i]["code"] in place. Returns {"filled","corrected","conflict","cleared"}.
    fix_existing=False: only FILL missing codes, never change/clear existing ones (for vision results)."""
    ref = [(c, norm_name(n)) for c, n in ref_pairs]
    names = [norm_name(r["name"]) for r in rows]
    n, m = len(rows), len(ref)
    if not n or not m:
        return {"filled": 0, "corrected": 0, "conflict": 0, "cleared": 0}
    sim = [[0.0] * m for _ in range(n)]
    for i in range(n):
        if not names[i]:
            continue
        for j in range(m):
            sm = difflib.SequenceMatcher(None, names[i], ref[j][1])
            if sm.real_quick_ratio() < match_thr or sm.quick_ratio() < match_thr:   # cheap upper bounds first
                continue
            v = sm.ratio()
            if v >= match_thr:
                sim[i][j] = v + (code_bonus if rows[i]["code"] == ref[j][0] else 0.0)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(dp[i - 1][j], dp[i][j - 1])
            if sim[i - 1][j - 1] > 0:
                best = max(best, dp[i - 1][j - 1] + sim[i - 1][j - 1])
            dp[i][j] = best
    i, j, match = n, m, {}
    while i and j:
        if sim[i - 1][j - 1] > 0 and abs(dp[i][j] - (dp[i - 1][j - 1] + sim[i - 1][j - 1])) < 1e-9:
            match[i - 1] = j - 1; i -= 1; j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    stat = {"filled": 0, "corrected": 0, "conflict": 0, "cleared": 0}
    for i, j in match.items():
        r, (rc, _) = rows[i], ref[j]
        raw = sim[i][j] - (code_bonus if r["code"] == rc else 0.0)
        if r["code"] == rc:
            continue
        if not r["code"]:
            r["code"] = rc
            r["flags"] = sorted(set(r.get("flags", [])) - {"no_code"} | {"code_from_reference"})
            stat["filled"] += 1
        elif raw >= fix_thr and fix_existing:
            r["ocr_code"] = r["code"]
            r["code"] = rc
            r["flags"] = sorted(set(r.get("flags", [])) | {"code_corrected"})
            stat["corrected"] += 1
        else:
            r["flags"] = sorted(set(r.get("flags", [])) | {"code_conflict"})
            stat["conflict"] += 1
    # once a code belongs to a name-matched row, an UNmatched row carrying the same code was mislabelled by OCR
    owners = {rows[i]["code"]: i for i in match if rows[i]["code"]}
    for i, r in enumerate(rows):
        if fix_existing and i not in match and r["code"] in owners and owners[r["code"]] != i:
            r["ocr_code"] = r["code"]
            r["code"] = None
            r["flags"] = sorted(set(r.get("flags", [])) | {"code_cleared"})
            stat["cleared"] += 1
    return stat


# ─── REMOVE "GHOST" VALUES USING THE IDENTITIES ──────────────────────────────
#  OCR sometimes reads a number twice (y off by ~1 row), so a neighbour's number is also attached to a row
#  that only had "-". If removing EXACTLY ONE value equal to a nearby row's value makes a failing identity
#  hold exactly, remove it (logged in "removed_values", flag "ghost_value_removed").
def _try_remove_ghost(statement_code, formulas, rows, by_code, k, tv):
    for f in formulas:
        for _, c in f:
            ent = by_code.get(c)
            if not ent or k >= len(ent[1]["values"]) or ent[1]["values"][k] is None:
                continue
            idx, row = ent
            v = row["values"][k]
            near = [rows[j]["values"][k] for j in (idx - 2, idx - 1, idx + 1, idx + 2)
                    if 0 <= j < len(rows) and j != idx and k < len(rows[j]["values"])]
            if v not in near or v == 0:
                continue
            row["values"][k] = None
            if abs(_formula_diff(statement_code, formulas, by_code, k, tv)) <= _tol(tv):
                row.setdefault("removed_values", {})[str(k)] = v
                row["flags"] = sorted(set(row.get("flags", [])) | {"ghost_value_removed"})
                return True
            row["values"][k] = v
    return False


def repair_ghost_values(statement_code, rows, columns):
    spec = CHECKS.get(statement_code, {})
    by_code = index_by_code(rows)
    fixed = 0
    for target, formulas in spec.items():
        if target not in by_code:
            continue
        for k in range(len(columns)):
            tv = _value(by_code, target, k)
            if tv is None or abs(_formula_diff(statement_code, formulas, by_code, k, tv)) <= _tol(tv):
                continue
            fixed += _try_remove_ghost(statement_code, formulas, rows, by_code, k, tv)
    return fixed


# ─── FIX WRONG OCR DIGITS USING THE IDENTITIES (only when the identity then holds EXACTLY) ──
#   a) "sibling column": replace a row's value by the same row's value in another period column
#      (e.g. Q1: this quarter = year to date);
#   b) "twins": total assets (270) always equals total resources (440) - take the side that balances.
#  The old value goes to "replaced_values"; the row gets the flag "value_fixed_by_identity".
def repair_digit_errors(statement_code, rows, columns):
    spec = CHECKS.get(statement_code, {})
    by_code = index_by_code(rows)
    n_col, fixed = len(columns), 0

    def holds(target, k):
        tv = _value(by_code, target, k)
        if tv is None:
            return True
        return abs(_formula_diff(statement_code, spec[target], by_code, k, tv)) <= _tol(tv)

    def mark(row, k, old):
        row.setdefault("replaced_values", {})[str(k)] = old
        row["flags"] = sorted(set(row.get("flags", [])) | {"value_fixed_by_identity"})

    def try_sibling(target, k, row):
        for k2 in range(min(n_col, len(row["values"]))):
            cand = row["values"][k2] if k2 != k else None
            old = row["values"][k] if k < len(row["values"]) else None
            if cand is None or old is None or cand == old:
                continue
            row["values"][k] = cand
            if holds(target, k):
                mark(row, k, old)
                return True
            row["values"][k] = old
        return False

    for target, formulas in spec.items():                       # a) sibling column
        if target not in by_code:
            continue
        for k in range(n_col):
            if holds(target, k):
                continue
            for c in [target] + [c for f in formulas for _, c in f]:
                if c in by_code and try_sibling(target, k, by_code[c][1]):
                    fixed += 1
                    break
    for a, b in TWINS.get(statement_code, []):                  # b) twins
        if a not in by_code or b not in by_code or a not in spec or b not in spec:
            continue
        ra, rb = by_code[a][1], by_code[b][1]
        for k in range(min(n_col, len(ra["values"]), len(rb["values"]))):
            va, vb = ra["values"][k], rb["values"][k]
            if va is None or vb is None or va == vb:
                continue
            for good, bad, row, old, new in ((a, b, rb, vb, va), (b, a, ra, va, vb)):
                if holds(good, k) and not holds(bad, k):
                    row["values"][k] = new
                    if holds(bad, k):
                        mark(row, k, old); fixed += 1
                    else:
                        row["values"][k] = old
                    break
    return fixed


# ─── PER-REPORT PROCESSING ───────────────────────────────────────────────────
def load_reference(path):
    """CSV code,name[,statement] -> {statement_code|None: [(code, name)]}"""
    ref = {}
    if not path:
        return ref
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            st = (row.get("statement") or "").strip() or None
            ref.setdefault(st, []).append((row["code"].strip(), (row.get("name") or "").strip()))
    return ref


def table_source_stems(t):
    """Crop-image stems of a table (from the cells' "src" field, set by step 9), top to bottom."""
    seen, out = set(), []
    for c in sorted(t["cells"], key=lambda c: c["position"][0]):
        src = c.get("src")
        if src and src not in seen:
            seen.add(src)
            out.append(src)
    return out


def _record_table(st, title, t, start):
    """Remember this table's rows (st["rows"][start:end]) and source images -> step 11 rebuilds the full report."""
    st.setdefault("table_rows", []).append({"title": title, "sources": table_source_stems(t),
                                            "start": start, "end": len(st["rows"])})


def _set_columns(st, cols, title, warnings):
    """Use the first table's period columns for the statement; warn if a later table has a different count."""
    if not st["columns"] and cols:
        st["columns"] = cols
    elif cols and len(cols) != len(st["columns"]):
        warnings.append({"table": title, "issue": "column_count_differs",
                         "expected": len(st["columns"]), "got": len(cols)})


def finalize_statements(statements, warnings, reference=None, repair=True, fix_existing=True, vision=False):
    """Auto-repairs (optional), identity checks, summary and duplicate-code warnings for every statement."""
    reference = reference or {}
    for st_code, st in statements.items():
        if repair:
            pairs = reference.get(st_code)
            if pairs:
                st["code_repair"] = repair_codes(st["rows"], pairs, fix_existing=fix_existing)
            n_ghost = repair_ghost_values(st_code, st["rows"], st["columns"])
            if n_ghost:
                st.setdefault("code_repair", {})["ghost_values_removed"] = n_ghost
            n_fix = repair_digit_errors(st_code, st["rows"], st["columns"])
            if n_fix:
                st.setdefault("code_repair", {})["values_fixed_by_identity"] = n_fix
        st["checks"] = run_checks(st_code, st["rows"], st["columns"])
        c = [x["status"] for x in st["checks"]]
        by_src = Counter(r.get("src") for r in st["rows"])
        st["summary"] = {"rows": len(st["rows"]), "rows_by_rule": by_src["rule"],
                         "rows_by_llm": by_src["llm"], "rows_by_geometry": by_src["y"],
                         **({"rows_by_vision": by_src["vision"]} if vision else {}),
                         "checks_ok": c.count("ok"), "checks_mismatch": c.count("mismatch")}
        seen = set()
        for r in st["rows"]:
            if r["code"] and r["code"] in seen:
                warnings.append({"statement": st_code, "code": r["code"], "issue": "duplicate_code"})
            seen.add(r["code"])


def _split_by_rules(body, roles):
    """Rule-split every row; consecutive ambiguous rows are grouped. -> list of list[dict] | ("amb", [rows])."""
    slots = []
    for r in body:
        rows = try_split_row(r, roles)
        if rows is not None:
            slots.append(rows)
        elif slots and isinstance(slots[-1], tuple):
            slots[-1][1].append(r)
        else:
            slots.append(("amb", [r]))
    return slots


def process_file(path, llm, out_dir, args, reference):
    doc = load_json(path)
    base = Path(path).stem
    warnings, statements = [], {}
    calls0, cached0 = (llm.n_calls, llm.n_cached) if llm else (0, 0)
    # step 9 also keeps notes / other tables; step 10 only handles the 3 core statements
    # (code + item + values) unless --include-other is given.
    tables = [t for t in doc.get("tables", [])
              if (getattr(args, "include_other", False) or t["statement"] in STATEMENT_CODE)
              and (not args.only or STATEMENT_CODE.get(t["statement"]) == args.only)]
    if args.max_tables:
        tables = tables[:args.max_tables]
    prompts_dir = out_dir / "prompts"

    for ti, t in enumerate(tables, 1):
        st_name = t["statement"]
        st_code = STATEMENT_CODE.get(st_name, st_name)
        title = t.get("title") or st_name
        st = statements.setdefault(st_code, {"statement_name": st_name, "columns": [],
                                             "rows": [], "tables": []})
        start_row = len(st["rows"])
        geo = None
        if not getattr(args, "no_geometry", False) and any(c.get("items") for c in t["cells"]):
            geo = rebuild_table(t["cells"])
        if geo is not None:                                   # ---- main path: y coordinates ----
            _set_columns(st, geo["columns"], title, warnings)
            n_val = len(st["columns"])
            for r in geo["rows"]:
                r["values"] = (r["values"] + [None] * n_val)[:n_val]
            st["rows"].extend(geo["rows"])
            for cy, kind, it in geo["orphans"]:
                warnings.append({"table": title, "issue": "orphan_item", "kind": kind,
                                 "text": it["text"], "y": round(cy)})
            st["tables"].append(title)
            _record_table(st, title, t, start_row)
            print(f"  [{ti}/{len(tables)}] {st_code} | {title[:50]} | {len(geo['rows'])} rows rebuilt from y, "
                  f"{len(geo['orphans'])} unmatched items")
            continue
        grid = cells_to_grid(t["cells"])
        header, body = split_header_body(grid)
        roles = detect_roles(grid)
        ref_pairs = reference.get(st_code) or reference.get(None) or []
        ref_lines = [f"{c} = {n}" for c, n in ref_pairs] or None
        _set_columns(st, header_columns(header, roles), title, warnings)
        n_val = len(st["columns"]) or len(roles["values"])

        # 1) rules: split every certain row; group ambiguous rows into consecutive runs
        slots = _split_by_rules(body, roles)
        n_rule = sum(len(x) for x in slots if isinstance(x, list))
        n_amb = sum(len(x[1]) for x in slots if isinstance(x, tuple))
        print(f"  [{ti}/{len(tables)}] {st_code} | {title[:50]} | {len(body)} rows: "
              f"{n_rule} split by rules, {n_amb} ambiguous -> LLM")

        # 2) LLM only for ambiguous rows (small chunks)
        ci = 0
        for slot in slots:
            if isinstance(slot, list):
                st["rows"].extend(slot)
                continue
            amb = slot[1]
            for k in range(0, len(amb), args.chunk_rows):
                chunk = amb[k:k + args.chunk_rows]
                ci += 1
                user = build_user_prompt(st_name, title, roles, header, chunk, ref_lines)
                if args.dump_prompts:
                    prompts_dir.mkdir(parents=True, exist_ok=True)
                    (prompts_dir / f"{base}__t{ti}_c{ci}.txt").write_text(
                        "=== SYSTEM ===\n" + SYSTEM_PROMPT + "\n\n=== USER ===\n" + user, encoding="utf-8")
                    continue
                if llm is None:
                    warnings.append({"table": title, "chunk": ci, "issue": "llm_skipped", "rows": len(chunk)})
                    continue
                try:
                    obj = llm.chat_json(SYSTEM_PROMPT, user)
                except LLMFatal:
                    raise
                except LLMError as e:
                    warnings.append({"table": title, "chunk": ci, "issue": "llm_failed", "detail": str(e)})
                    print(f"    ! chunk {ci}: {e}", file=sys.stderr)
                    continue
                token_set = set()
                for r in chunk:
                    for cell in r[1:]:
                        token_set |= number_tokens(cell)
                st["rows"].extend(normalize_rows(obj.get("rows") or [], n_val, token_set, title, warnings))
        st["tables"].append(title)
        _record_table(st, title, t, start_row)

    if args.dump_prompts:
        return None

    finalize_statements(statements, warnings, reference, repair=not getattr(args, "no_repair", False))
    result = {k: doc.get(k) for k in ("company_code", "report_code", "year", "company_name")}
    result.update({"model": llm.model if llm else None, "statements": statements, "warnings": warnings,
                   "llm_stats": {"calls": (llm.n_calls - calls0) if llm else 0,
                                 "cached": (llm.n_cached - cached0) if llm else 0}})
    out_path = out_dir / f"{base}_clean.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run(in_path, out_dir, llm, args):
    in_path, out_dir = Path(in_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not in_path.exists():
        sys.exit(f"--in path not found: {in_path.resolve()}")
    files = [in_path] if in_path.is_file() else sorted(
        p for p in in_path.glob("*.json") if not p.stem.endswith("_clean"))
    if not files:
        sys.exit(f"No .json files (other than *_clean.json) in: {in_path.resolve()}")
    ref_path = args.reference
    if not ref_path and not getattr(args, "no_reference", False):
        ref_path = REFERENCE_CSV if REFERENCE_CSV.exists() else None
    reference = load_reference(ref_path)
    results = {}
    for p in files:
        print(f"== {p.name}")
        results[p.name] = process_file(p, llm, out_dir, args, reference)
    return results


def print_summary(results):
    for name, res in results.items():
        if not res:
            continue
        print(f"\n{name}:")
        for st_code, st in res["statements"].items():
            s = st["summary"]
            print(f"  {st_code:17s} {s['rows']:3d} rows (y {s['rows_by_geometry']}, rules {s['rows_by_rule']}, "
                  f"LLM {s['rows_by_llm']}) | identities ok {s['checks_ok']}, mismatch {s['checks_mismatch']}")
            cr = st.get("code_repair") or {}
            if any(cr.values()):
                print(f"      codes from reference: filled {cr.get('filled', 0)}, corrected {cr.get('corrected', 0)}, "
                      f"conflict {cr.get('conflict', 0)}, cleared {cr.get('cleared', 0)}; "
                      f"ghost values removed: {cr.get('ghost_values_removed', 0)}; "
                      f"values fixed by identity: {cr.get('values_fixed_by_identity', 0)}")
            for c in st["checks"]:
                if c["status"] == "mismatch":
                    print(f"      MISMATCH [{c['column']}] {c['check']}: printed {c['expected']:,} vs computed {c['computed']:,}"
                          + (f" (missing {c['missing_components']})" if c["missing_components"] else ""))
        kinds = Counter(w["issue"] for w in res["warnings"])
        if kinds:
            print("  warnings:", dict(kinds))


def main():
    ap = argparse.ArgumentParser(description="Step 10: clean the core statements + check accounting identities")
    ap.add_argument("--in", dest="inp", required=True, type=Path, help="step 9 JSON folder (or file)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--provider", choices=list(PROVIDERS), default="openrouter")
    ap.add_argument("--model"); ap.add_argument("--base-url"); ap.add_argument("--api-key")
    ap.add_argument("--reasoning-effort", default="low", choices=["", "none", "low", "medium", "high"],
                    help="reasoning effort sent to the model; 'none' = do not send it (PowerShell drops \"\")")
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--chunk-rows", type=int, default=25, help="rows per LLM call (lower it if rows get dropped)")
    ap.add_argument("--sleep", type=float, default=2.0, help="pause between calls (s) to avoid rate limits")
    ap.add_argument("--max-retries", type=int, default=6)
    ap.add_argument("--reference", type=Path,
                    help="reference code list CSV: code,name,statement (default: data/tt200_reference.csv)")
    ap.add_argument("--no-reference", action="store_true", help="do not assign/fix codes from the reference list")
    ap.add_argument("--only", choices=list(CHECKS), help="process one statement type only")
    ap.add_argument("--max-tables", type=int, default=0, help="process only the first N tables (cheap test)")
    ap.add_argument("--include-other", action="store_true",
                    help="also process notes / other tables (default: only the 3 core statements)")
    ap.add_argument("--no-repair", action="store_true",
                    help="disable every auto-repair (codes from reference, ghost values, identity fixes) "
                         "-> measures the raw model output")
    ap.add_argument("--no-geometry", action="store_true",
                    help="do not use step 6 y coordinates (rules + LLM only)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-llm", action="store_true",
                    help="no LLM calls (tables with items are fully handled by y; ambiguous rows are skipped)")
    ap.add_argument("--dump-prompts", action="store_true", help="only write the prompts to files, no API calls")
    a = ap.parse_args()

    llm = None if (a.dump_prompts or a.no_llm) else build_llm(a, a.out)
    try:
        res = run(a.inp, a.out, llm, a)
    except LLMFatal as e:
        sys.exit(f"\nLLM STOPPED:\n{e}")
    if a.dump_prompts:
        print(f"\nPrompts written to {a.out / 'prompts'}")
    else:
        print_summary(res)
        if llm:
            print(f"\nLLM: {llm.n_calls} calls, {llm.n_cached} cache hits")


if __name__ == "__main__":
    main()
