#!/usr/bin/env python3
"""
webapp/app.py - Localhost web demo for the BCTC pipeline.

Run (from the pipeline folder, with the Python that has the pipeline installed):
    py -3.10 webapp/app.py            ->  open http://127.0.0.1:5000

Flow: upload PDF/images -> one image per page -> run main.py (steps 1..9) in a separate process
(webapp/run_job.py) -> track progress by counting each step's output files -> return the result per page.

Environment variables (optional):
    BCTC_DPI       DPI for PDF -> image (default 300, same as the pipeline)
    BCTC_MAX_PAGES max pages per run (default 120)
    GROQ_API_KEY   if set, the UI lets you enable "fix text with the LLM" (step 8)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from tools.pdf_to_pipeline_input import pdf_page_count, render_pdf_pages  # noqa: E402
from utils.common import IMAGE_EXTS, count_files  # noqa: E402

JOBS_DIR = HERE / "jobs"
STATIC_DIR = HERE / "static"
STATS_FILE = HERE / "stats.json"

MAX_FILES = int(os.environ.get("BCTC_MAX_FILES", "20"))


def doc_name(k: int) -> str:
    """Pipeline report name of the k-th uploaded document (1-based): <COMPANY>_<REPORT>_<YEAR>.
    Every PDF is its own report, so steps 8/9 never merge pages of different files."""
    return f"D{k:02d}_WEB_2025"
PDF_DPI = int(os.environ.get("BCTC_DPI", "300"))
MAX_PAGES = int(os.environ.get("BCTC_MAX_PAGES", "120"))

STEP_KEYS = ["convert", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
STEP_LABELS = {
    "convert": "Preparing page images",
    "1": "Text recognition (Surya OCR)",
    "2": "Number recognition (PaddleOCR)",
    "3": "Merging OCR results",
    "4": "Table detection (YOLO)",
    "5": "Table structure analysis",
    "6": "Matching text to table cells",
    "7": "Building page Markdown",
    "8": "Finalizing & merging report",
    "9": "Consolidating by statement",
}
# Estimated seconds per page (CPU) until real timings of earlier runs are available.
DEFAULT_PER_PAGE = {"convert": 1.5, "1": 25.0, "2": 12.0, "3": 0.3, "4": 3.0, "5": 6.0,
                    "6": 1.0, "7": 0.3, "8": 1.0, "8_llm": 8.0, "9": 1.0}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 400 * 1024 * 1024

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
JOB_QUEUE: "queue.Queue[str]" = queue.Queue()
JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")


# ─── Timings of earlier runs (the ETA gets more accurate over time) ───────────
def load_stats() -> dict:
    try:
        return json.loads(STATS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_stats(durations: dict[str, float], pages: int, llm: bool) -> None:
    if pages <= 0:
        return
    st = load_stats()
    for key, dur in durations.items():
        k = "8_llm" if (key == "8" and llm) else key
        per_page = max(dur, 0.0) / pages
        st[k] = round(per_page if k not in st else 0.5 * st[k] + 0.5 * per_page, 3)
    try:
        STATS_FILE.write_text(json.dumps(st, indent=2), encoding="utf-8")
    except Exception:
        pass


def est_per_page(key: str, llm: bool) -> float:
    k = "8_llm" if (key == "8" and llm) else key
    st = load_stats()
    return float(st.get(k, DEFAULT_PER_PAGE[k]))


# ─── PDF / images -> page images named for the pipeline + light JPEG previews ──
def _make_preview(png: Path, prev_dir: Path, n: int) -> None:
    with Image.open(png) as im:
        im = im.convert("RGB")
        im.thumbnail((1700, 2400))
        im.save(prev_dir / f"{n}.jpg", "JPEG", quality=85)


def convert_input(job: dict) -> None:
    """Every uploaded PDF (or the set of images) -> <doc>_<page>.png in input/.
    Previews are numbered globally (1..total) in upload order; job["docs"][k]["start"] is a document's
    first global page."""
    jd = Path(job["dir"])
    inp, prev = jd / "input", jd / "preview"
    inp.mkdir(exist_ok=True)
    prev.mkdir(exist_ok=True)
    raw_dir = jd / "raw"
    docs = job["docs"]

    if job["kind"] == "pdf":
        for d in docs:
            d["pages"] = pdf_page_count(raw_dir / d["raw"])
            if d["pages"] < 1:
                raise RuntimeError(f"{d['name']} has no pages.")
    else:
        docs[0]["pages"] = len(list(raw_dir.iterdir()))
    total, start = 0, 1
    for d in docs:
        d["start"], start = start, start + d["pages"]
        total += d["pages"]
    _check_pages(total)
    job["pages"] = total

    g = 0                                               # global page number
    for d in docs:
        for i, out in _write_pages(job, d, raw_dir, inp):
            g += 1
            _make_preview(out, prev, g)
            job["converted"] = g


def _write_pages(job: dict, d: dict, raw_dir: Path, inp: Path):
    """Write the pages of one document as <doc>_<n>.png; yields (n, path) after each page."""
    if job["kind"] == "pdf":
        for i, pix in render_pdf_pages(raw_dir / d["raw"], PDF_DPI):
            _check_cancel(job)
            out = inp / f"{d['doc']}_{i}.png"
            pix.save(str(out))
            yield i, out
    else:
        for i, raw in enumerate(sorted(raw_dir.iterdir()), 1):
            _check_cancel(job)
            out = inp / f"{d['doc']}_{i}.png"
            with Image.open(raw) as im:
                ImageOps.exif_transpose(im).convert("RGB").save(out, "PNG")
            yield i, out


def _check_pages(n: int) -> None:
    if n < 1:
        raise RuntimeError("The upload has no pages.")
    if n > MAX_PAGES:
        raise RuntimeError(f"The file has {n} pages, over the demo limit of {MAX_PAGES} "
                           f"(set the BCTC_MAX_PAGES environment variable to raise it).")


class Cancelled(Exception):
    pass


def _check_cancel(job: dict) -> None:
    if job.get("cancel"):
        raise Cancelled()


# ─── Pipeline progress, from the number of output files of each step ──────────
def _pages_without_tables(yolo_dir: Path) -> int:
    n = 0
    for f in yolo_dir.glob("*.json"):
        try:
            if not json.loads(f.read_text(encoding="utf-8")).get("tables"):
                n += 1
        except Exception:
            pass
    return n


def compute_fractions(job: dict, banners: set[int]) -> tuple[dict[str, float], str]:
    """-> (completion 0..1 of every step, detail text for the current step)."""
    out = Path(job["dir"]) / "output"
    N = max(job["pages"], 1)
    c = {
        1: count_files(out / "01_surya_ocr"), 2: count_files(out / "02_paddle_numbers"),
        3: count_files(out / "03_merged_ocr"), 4: count_files(out / "04_yolo_detect"),
        7: count_files(out / "07_markdown_tables", "*.md"),
    }
    n_crops = count_files(out / "04_table_crops", "*.jpg", "*.png")
    c[5] = count_files(out / "05_table_structure")
    c[6] = count_files(out / "06_matched_cells")

    started = {k: (k in banners or c[k] > 0) for k in (1, 2, 3, 4, 5, 6, 7)}
    started[8] = (out / "08_postprocess").exists() or (out / "final_reports").exists() or 8 in banners
    started[9] = (out / "09_consolidated_reports").exists() or 9 in banners
    current = max([k for k, v in started.items() if v] or [1])

    frac = {"convert": 1.0}
    detail = ""
    for k in range(1, 10):
        key = str(k)
        if k < current:
            frac[key] = 1.0
        elif k > current:
            frac[key] = 0.0
        else:
            if k in (1, 2, 3, 4, 7):
                frac[key] = min(c[k] / N, 1.0)
                detail = f"{min(c[k], N)}/{N} pages"
            elif k == 5:
                frac[key] = min(c[5] / n_crops, 1.0) if n_crops else 0.0
                detail = f"{c[5]}/{n_crops} tables" if n_crops else ""
            elif k == 6:
                total6 = n_crops + (_pages_without_tables(out / "04_yolo_detect") if c[4] >= N else 0)
                frac[key] = min(c[6] / total6, 1.0) if total6 else 0.0
            elif k == 8:
                if job["llm"]:
                    done = 0
                    pp = out / "08_postprocess"
                    if pp.exists():
                        for sub in pp.iterdir():
                            if sub.is_dir() and sub.name != "original":
                                done = max(done, count_files(sub / "md_pages", "*.md"))
                    frac[key] = min(done / N, 0.95)
                    detail = f"{min(done, N)}/{N} pages"
                else:
                    frac[key] = 0.3
            else:
                frac[key] = 0.3
    return frac, detail


def update_progress(job: dict, banners: set[int], timeline: dict[str, float]) -> None:
    now = time.time()
    N = max(job["pages"], 1)
    if job["state"] == "converting":
        frac = {k: 0.0 for k in STEP_KEYS}
        frac["convert"] = job["converted"] / N if job["pages"] else 0.0
        current_key, detail = "convert", (f"{job['converted']}/{job['pages']} pages" if job["pages"] else "")
    else:
        frac, detail = compute_fractions(job, banners)
        if job["state"] == "done":
            frac = {k: 1.0 for k in STEP_KEYS}
        current_key = next((k for k in STEP_KEYS if frac[k] < 1.0), "9")
        for k in STEP_KEYS:
            if (k != "convert" and frac[k] > 0) or k == current_key:
                timeline.setdefault(k, now)

    est = {k: est_per_page(k, job["llm"]) * N for k in STEP_KEYS}
    total_est = sum(est.values())
    done_est = sum(est[k] * frac[k] for k in STEP_KEYS)
    pct = done_est / total_est if total_est else 0.0

    elapsed = now - job["t0"]
    factor = 1.0
    if done_est >= 0.08 * total_est and elapsed > 15:
        factor = min(max(elapsed / done_est, 0.25), 6.0)
    eta = max((total_est - done_est) * factor, 0.0)
    prev = job.get("eta")
    if prev is not None and job["state"] != "done":
        eta = 0.6 * prev + 0.4 * eta if abs(eta - prev) < 600 else eta
    steps = []
    for k in STEP_KEYS:
        status = "done" if frac[k] >= 1.0 else ("active" if k == current_key else "pending")
        steps.append({"key": k, "label": STEP_LABELS[k], "status": status})
    job.update(
        pct=1.0 if job["state"] == "done" else min(pct, 0.99),
        eta=0.0 if job["state"] == "done" else eta,
        steps=steps, step_label=STEP_LABELS[current_key], step_detail=detail,
    )


# ─── Worker: one job at a time (heavy models, no parallel runs) ───────────────
BANNER_RE = re.compile(r"STEP\s+(\d+)\s*:")          # printed by utils.common.print_step_banner


def run_job(job: dict) -> None:
    jd = Path(job["dir"])
    banners: set[int] = set()
    timeline: dict[str, float] = {}
    log_tail: collections.deque = job["log_tail"]
    job["t0"] = time.time()
    try:
        job["state"] = "converting"
        timeline["convert"] = time.time()
        stop = threading.Event()

        def ticker():
            while not stop.is_set():
                update_progress(job, banners, timeline)
                stop.wait(0.7)

        t = threading.Thread(target=ticker, daemon=True)
        t.start()
        try:
            convert_input(job)
        finally:
            stop.set()
            t.join()
        _check_cancel(job)

        job["state"] = "running"
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        cmd = [sys.executable, "-u", str(HERE / "run_job.py"), "--job-dir", str(jd)]
        if job["llm"]:
            cmd.append("--llm")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        job["proc"] = proc
        log_f = open(jd / "log.txt", "w", encoding="utf-8")

        def reader():
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip()
                log_f.write(line + "\n")
                log_f.flush()
                if line.strip():
                    log_tail.append(line)
                m = BANNER_RE.search(line)
                if m:
                    banners.add(int(m.group(1)))
                if re.search(r"\[\d/3\]", line):
                    banners.add(8)

        rt = threading.Thread(target=reader, daemon=True)
        rt.start()
        while proc.poll() is None:
            if job.get("cancel"):
                proc.terminate()
                break
            update_progress(job, banners, timeline)
            time.sleep(0.7)
        proc.wait()
        rt.join(timeout=3)
        log_f.close()
        _check_cancel(job)

        if proc.returncode != 0:
            raise RuntimeError(_friendly_error(list(log_tail), proc.returncode))
        pages = read_result(job)
        if not any(p.strip() for p in pages):
            raise RuntimeError("The pipeline finished but extracted no content "
                               "(no tables or text found). Please check the input.")
        job["state"] = "done"
        update_progress(job, banners, timeline)
        _record_stats(timeline, job)
    except Cancelled:
        job["state"] = "cancelled"
    except Exception as e:  # noqa: BLE001
        job["state"] = "error"
        job["error"] = str(e)
    finally:
        job["proc"] = None
        job["elapsed_final"] = time.time() - job["t0"]


def _record_stats(timeline: dict[str, float], job: dict) -> None:
    end = time.time()
    keys = [k for k in STEP_KEYS if k in timeline]
    durations = {}
    for i, k in enumerate(keys):
        nxt = timeline[keys[i + 1]] if i + 1 < len(keys) else end
        durations[k] = nxt - timeline[k]
    save_stats(durations, job["pages"], job["llm"])


def _friendly_error(tail: list[str], rc: int) -> str:
    text = "\n".join(tail[-12:])
    if "VietFinTab" in text or "TABLE_STRUCT" in text:
        hint = "Table structure model (models/model_39_VietFinTab.pth) not found. "
    elif "No module named" in text:
        hint = "A Python package is missing (see the last log lines). "
    else:
        hint = ""
    return f"{hint}Pipeline stopped with exit code {rc}.\n\n{text}"


def worker_loop() -> None:
    while True:
        jid = JOB_QUEUE.get()
        job = JOBS.get(jid)
        if job and not job.get("cancel"):
            run_job(job)


# ─── Result: split final_reports/<doc>.md on the <!-- page N --> markers ──────
PAGE_SPLIT = re.compile(r"<!--\s*page\s+(\d+)\s*-->")


def read_result(job: dict) -> list[str]:
    """Markdown of every page, in global page order (all documents one after another)."""
    out = Path(job["dir"]) / "output"
    pages = [""] * job["pages"]
    for d in job["docs"]:
        final = out / "final_reports" / f"{d['doc']}.md"
        if final.exists():
            parts = PAGE_SPLIT.split(final.read_text(encoding="utf-8"))
            for i in range(1, len(parts) - 1, 2):
                n = int(parts[i])
                if 1 <= n <= d["pages"]:
                    pages[d["start"] + n - 2] = parts[i + 1].strip()
            continue
        for n in range(1, d["pages"] + 1):                 # fallback: step 7 per-page markdown
            f = out / "07_markdown_tables" / f"{d['doc']}_{n}.md"
            if f.exists():
                pages[d["start"] + n - 2] = f.read_text(encoding="utf-8").strip()
    return pages


def _docs_public(job: dict) -> list[dict]:
    return [{"name": d["name"], "start": d.get("start", 1), "pages": d.get("pages", 0)} for d in job["docs"]]


# ─── HTTP ─────────────────────────────────────────────────────────────────────
def _get_job(jid: str) -> dict:
    if not JOB_ID_RE.match(jid) or jid not in JOBS:
        abort(404)
    return JOBS[jid]


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html", max_age=0)  # no stale UI after updates


@app.get("/api/config")
def config():
    return jsonify(llm_available=bool(os.environ.get("GROQ_API_KEY")), max_pages=MAX_PAGES)


@app.post("/api/upload")
def upload():
    files = [f for f in request.files.getlist("files") if f.filename]
    if not files:
        return jsonify(error="No file selected."), 400
    pdfs = [f for f in files if f.filename.lower().endswith(".pdf")]
    imgs = [f for f in files if Path(f.filename).suffix.lower() in IMAGE_EXTS]
    if not pdfs and not imgs:
        return jsonify(error="Only PDF or image files (JPG, PNG, BMP, TIFF, WEBP) are supported."), 400
    if len(pdfs) > MAX_FILES:
        return jsonify(error=f"At most {MAX_FILES} PDFs per run (set BCTC_MAX_FILES to raise it)."), 400

    jid = uuid.uuid4().hex[:12]
    jd = JOBS_DIR / jid
    raw = jd / "raw"
    raw.mkdir(parents=True)
    if pdfs:                                    # every PDF = one report; images are ignored when PDFs are present
        docs = []
        for k, f in enumerate(pdfs, 1):
            f.save(raw / f"{k:04d}.pdf")
            docs.append({"name": f.filename, "raw": f"{k:04d}.pdf", "doc": doc_name(k)})
        kind = "pdf"
        name = pdfs[0].filename if len(pdfs) == 1 else f"{len(pdfs)} PDFs ({pdfs[0].filename}, …)"
    else:
        for i, f in enumerate(imgs, 1):
            f.save(raw / f"{i:04d}{Path(f.filename).suffix.lower()}")
        kind = "images"
        name = imgs[0].filename if len(imgs) == 1 else f"{len(imgs)} images ({imgs[0].filename}, …)"
        docs = [{"name": name, "raw": None, "doc": doc_name(1)}]

    job = {
        "id": jid, "dir": str(jd), "kind": kind, "filename": name, "docs": docs, "state": "queued",
        "llm": request.form.get("llm") == "1" and bool(os.environ.get("GROQ_API_KEY")),
        "pages": 0, "converted": 0, "pct": 0.0, "eta": None, "steps": [], "step_label": "Waiting in queue…",
        "step_detail": "", "error": "", "log_tail": collections.deque(maxlen=60), "t0": time.time(),
        "proc": None, "cancel": False,
    }
    with JOBS_LOCK:
        JOBS[jid] = job
    JOB_QUEUE.put(jid)
    return jsonify(job_id=jid)


@app.get("/api/status/<jid>")
def status(jid):
    job = _get_job(jid)
    elapsed = job.get("elapsed_final", time.time() - job["t0"])
    return jsonify(
        id=jid, state=job["state"], filename=job["filename"], pages=job["pages"], pct=round(job["pct"], 4),
        eta=job["eta"], elapsed=round(elapsed, 1), steps=job["steps"], step_label=job["step_label"],
        step_detail=job["step_detail"], llm=job["llm"], error=job["error"],
        queue_ahead=max(JOB_QUEUE.qsize() - (1 if job["state"] == "queued" else 0), 0),
    )


@app.get("/api/result/<jid>")
def result(jid):
    job = _get_job(jid)
    if job["state"] != "done":
        return jsonify(error="Result not ready yet."), 409
    return jsonify(filename=job["filename"], total=job["pages"], pages=read_result(job), docs=_docs_public(job),
                   elapsed=round(job.get("elapsed_final", 0), 1))


@app.get("/api/download/<jid>")
def download(jid):
    job = _get_job(jid)
    pages = read_result(job)
    parts = []
    for d in job["docs"]:
        if len(job["docs"]) > 1:
            parts.append(f"<!-- document: {d['name']} -->\n\n# {d['name']}")
        parts += [f"<!-- page {n} -->\n\n{pages[d['start'] + n - 2]}" for n in range(1, d["pages"] + 1)
                  if pages[d["start"] + n - 2].strip()]
    text = "\n\n".join(parts)
    stem = (Path(job["filename"]).stem if len(job["docs"]) == 1 else "bctc_results") or "bctc"
    return Response(text, mimetype="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{_quote(stem)}.md"})


def _quote(s: str) -> str:
    from urllib.parse import quote
    return quote(s, safe="")


@app.post("/api/cancel/<jid>")
def cancel(jid):
    job = _get_job(jid)
    job["cancel"] = True
    proc = job.get("proc")
    if proc and proc.poll() is None:
        proc.terminate()
    if job["state"] == "queued":
        job["state"] = "cancelled"
    return jsonify(ok=True)


@app.get("/jobs/<jid>/preview/<int:n>.jpg")
def preview(jid, n):
    job = _get_job(jid)
    return send_from_directory(Path(job["dir"]) / "preview", f"{n}.jpg", max_age=3600)


def main() -> None:
    ap = argparse.ArgumentParser(description="BCTC pipeline web demo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    JOBS_DIR.mkdir(exist_ok=True)
    threading.Thread(target=worker_loop, daemon=True).start()
    url = f"http://{a.host}:{a.port}"
    print(f"\n  BCTC Extractor demo: {url}\n  (Ctrl+C to stop)\n")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=a.host, port=a.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
