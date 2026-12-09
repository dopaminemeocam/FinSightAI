r"""
pdf_to_pipeline_input.py - Convert one financial-report PDF into one image per page, named
<COMPANY>_<REPORT>_<YEAR>_<PAGE>.png as the pipeline expects. Uses PyMuPDF (no Poppler needed).

main.py --pdf and the web demo use these functions; it can also be run on its own:
    py -3.10 tools/pdf_to_pipeline_input.py --pdf "bao_cao.pdf" --company FPT --report Q1 --year 2026 --out pipeline_input
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def sanitize_code(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", text)


def pdf_page_count(pdf_path: Path) -> int:
    import pymupdf
    with pymupdf.open(str(pdf_path)) as doc:
        return len(doc)


def render_pdf_pages(pdf_path: Path, dpi: int = 300, first_page: int | None = None, last_page: int | None = None):
    """Yield (page_number, pixmap) for pages first_page..last_page (1-based, inclusive). pixmap.save('x.png')."""
    import pymupdf
    with pymupdf.open(str(pdf_path)) as doc:
        first = max(first_page or 1, 1)
        last = min(last_page or len(doc), len(doc))
        for n in range(first, last + 1):
            yield n, doc[n - 1].get_pixmap(dpi=dpi)


def convert_one_pdf(pdf_path: Path, company: str, report: str, year: str, out_dir: Path, dpi: int = 300,
                    first_page: int | None = None, last_page: int | None = None) -> tuple[bool, str]:
    """Convert one PDF. -> (ok, message)."""
    company, report, year = sanitize_code(company), sanitize_code(report), sanitize_code(year)
    if not re.fullmatch(r"\d{4}", year):
        return False, f"--year '{year}' is not 4 digits"
    if not pdf_path.exists():
        return False, f"file not found: {pdf_path}"
    try:
        import pymupdf  # noqa: F401  (availability check)
    except ImportError:
        return False, "PyMuPDF is missing (run: py -3.10 -m pip install PyMuPDF)"

    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    try:
        for page_num, pix in render_pdf_pages(pdf_path, dpi, first_page, last_page):
            pix.save(str(out_dir / f"{company}_{report}_{year}_{page_num}.png"))
            n += 1
    except Exception as e:
        return False, f"conversion error: {e}"
    return True, f"{n} pages -> {company}_{report}_{year}_*.png"


def main():
    ap = argparse.ArgumentParser(description="Convert a financial-report PDF -> page images for the pipeline")
    ap.add_argument("--pdf", type=Path, required=True, help="PDF path")
    ap.add_argument("--company", required=True, help="company code, e.g. FPT")
    ap.add_argument("--report", required=True, help="report type, e.g. Q1, CN")
    ap.add_argument("--year", required=True, help="year, e.g. 2025")
    ap.add_argument("--out", type=Path, default=Path("pipeline_input"), help="output image folder")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--first-page", type=int, default=None)
    ap.add_argument("--last-page", type=int, default=None)
    a = ap.parse_args()
    ok, msg = convert_one_pdf(a.pdf, a.company, a.report, a.year, a.out, a.dpi, a.first_page, a.last_page)
    print(("OK    " if ok else "ERROR ") + msg)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
