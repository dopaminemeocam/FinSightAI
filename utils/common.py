"""
utils/common.py - Helpers shared across the pipeline.
"""

import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_CSV = PROJECT_ROOT / "data" / "tt200_reference.csv"   # official TT200 code list (step 10)
LLM_MODELS_JSON = PROJECT_ROOT / "config" / "llm_models.json"     # models for step 8

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


# ─── LOGGING ──────────────────────────────────────────────────────────────────

def setup_logger(name: str, log_path: Path | None = None) -> logging.Logger:
    """Logger that writes to the console and, if given, to a file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s │ %(message)s",
        datefmt="%H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ─── FILE I/O ─────────────────────────────────────────────────────────────────

def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Path, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_cells(path: Path) -> list[dict]:
    """Cells of a table file: {"cells": [...]} or a bare list."""
    d = load_json(path)
    return d.get("cells", []) if isinstance(d, dict) else d


def count_files(folder: Path, *patterns: str) -> int:
    """Number of files in folder matching any pattern (default *.json); 0 if the folder is missing."""
    if not folder.exists():
        return 0
    return sum(len(list(folder.glob(p))) for p in (patterns or ("*.json",)))


def find_image(folder: Path | None, stem: str,
               exts=(".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")) -> Path | None:
    """First existing <folder>/<stem><ext>, or None."""
    if not folder:
        return None
    for ext in exts:
        p = folder / (stem + ext)
        if p.exists():
            return p
    return None


def collect_images(folder: Path, exts: set[str], single: str = "") -> list[Path]:
    """Image files in folder (or just `single` if given)."""
    if single:
        p = folder / single
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        return [p]
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


# ─── TABLE CELLS ──────────────────────────────────────────────────────────────

def cells_to_grid(cells: list[dict], text: Callable[[dict], str] | None = None,
                  include_rowspan: bool = False) -> list[list[str]]:
    """Cells {position: [row, col, rowspan, colspan], text} -> 2D list of strings.
    Each cell's text goes to its top-left slot. Rows = last start row + 1, or the last row
    covered by a rowspan when include_rowspan=True."""
    if not cells:
        return []
    text = text or (lambda c: (c.get("text") or "").strip())
    n_rows = max(c["position"][0] + (c["position"][2] if include_rowspan else 1) for c in cells)
    n_cols = max(c["position"][1] + c["position"][3] for c in cells)
    grid = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    for c in cells:
        r, col = c["position"][0], c["position"][1]
        if 0 <= r < n_rows and 0 <= col < n_cols:
            grid[r][col] = text(c)
    return grid


def row_cells(cells: list[dict], row_idx: int) -> list[dict]:
    """Cells starting on row_idx, sorted by column."""
    return sorted((c for c in cells if c["position"][0] == row_idx), key=lambda c: c["position"][1])


# ─── BBOX HELPERS ─────────────────────────────────────────────────────────────

def fix_bbox(bbox: list) -> list[int]:
    """Fix swapped x1/x2 or y1/y2 and cast to int."""
    if not bbox or len(bbox) < 4:
        return [0, 0, 0, 0]
    x1, y1, x2, y2 = bbox[:4]
    return [int(min(x1, x2)), int(min(y1, y2)), int(max(x1, x2)), int(max(y1, y2))]


def is_valid_bbox(bbox: list) -> bool:
    if not bbox or len(bbox) < 4:
        return False
    x1, y1, x2, y2 = bbox[:4]
    return x2 > x1 and y2 > y1


def bbox_area(bbox: list) -> int:
    b = fix_bbox(bbox)
    return (b[2] - b[0]) * (b[3] - b[1])


def get_center(bbox: list) -> tuple[float, float]:
    b = fix_bbox(bbox)
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def point_in_bbox(pt: tuple, bbox: list) -> bool:
    x, y = pt
    b = fix_bbox(bbox)
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def compute_iou(b1: list, b2: list) -> float:
    a, b = fix_bbox(b1), fix_bbox(b2)
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area1 = (a[2] - a[0]) * (a[3] - a[1])
    area2 = (b[2] - b[0]) * (b[3] - b[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def center_distance(b1: list, b2: list) -> float:
    c1, c2 = get_center(b1), get_center(b2)
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


def overlap_ratio_x(a: list, b: list) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    w = min(a[2] - a[0], b[2] - b[0])
    return inter / w if w > 0 else 0.0


def overlap_ratio_y(a: list, b: list) -> float:
    inter = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    h = min(a[3] - a[1], b[3] - b[1])
    return inter / h if h > 0 else 0.0


# ─── NUMBER DETECTION & CONVERSION ───────────────────────────────────────────

_NUMERIC_RE = re.compile(r'^\(?\d[\d.,\s]*\)?$')


def is_numeric_text(text: str) -> bool:
    """True if text is an accounting number: 1.234, (1.234.567), ..."""
    if not text:
        return False
    return bool(_NUMERIC_RE.match(text.strip()))


def convert_accounting_number(text: str) -> str:
    """Accounting format -> plain number text: (1,234) -> -1234, 1,234.56 -> 1234.56, (1.234.567) -> -1.234.567"""
    text = text.strip()
    if not text:
        return text
    is_negative = text.startswith('(') and text.endswith(')')
    if is_negative:
        text = text[1:-1]
    text = text.replace(',', '')            # drop thousands separators
    return f"-{text}" if is_negative else text


def normalize_number_text(text: str) -> str:
    """Normalise an accounting number; non-numeric text is returned unchanged."""
    if not is_numeric_text(text):
        return text
    return convert_accounting_number(text)


def clean_number_text(text: str) -> str:
    """Keep a number as printed in the report, only removing stray spaces: '(1. 234)' -> '(1.234)'.
    Negative numbers stay in parentheses and separators are not changed, so cell text matches the
    source document (and the ground truth). parse_number() in step 10 reads this format directly.
    Non-numeric text is returned unchanged."""
    if not is_numeric_text(text):
        return text
    return re.sub(r"\s+", "", text)


# ─── TIMING / CONSOLE ─────────────────────────────────────────────────────────

class Timer:
    def __init__(self):
        self._start = time.time()

    def elapsed(self) -> float:
        return time.time() - self._start

    def elapsed_str(self) -> str:
        t = self.elapsed()
        if t >= 60:
            return f"{int(t // 60)}m {t % 60:.1f}s"
        return f"{t:.2f}s"


def print_step_banner(step_num: int, title: str):
    # webapp/app.py parses "STEP <n>:" from this line to track progress
    print(f"\n{'═'*60}")
    print(f"  STEP {step_num}: {title}")
    print(f"{'═'*60}")


def print_summary(success: int, total: int, elapsed: str):
    print(f"\n  ✔  Succeeded : {success}/{total}")
    print(f"  ⏱  Time      : {elapsed}")
    print(f"{'─'*60}\n")
