"""
steps/step2_paddle_numbers.py
──────────────────────────────
STEP 2: extract NUMBERS from the whole page with PaddleOCR (3.x API: predict / rec_texts / rec_polys)
  - keeps only tokens recognised as accounting numbers
  - output: <stem>.json  {"ocr": [{"text": str, "bbox": [x1,y1,x2,y2]}]}

Crash isolation: on some nearly empty pages (e.g. a page with only the letterhead) PaddleOCR can crash at the
NATIVE level (segfault / killed by the OS or CUDA): no Python traceback, try/except cannot catch it.
So OCR runs in a child process: if the child dies, the parent logs the error, writes an empty result for that
page and moves on instead of the whole pipeline dying.

Speed: one LONG-LIVED child process loads PaddleOCR once and handles N images in a row
(N = PADDLE_RESTART_EVERY in config/settings.py, default 25; 1 = a fresh process per image, the old behaviour).
If the child crashes or hangs longer than timeout_sec, only the current image is skipped and the child is
restarted for the next image.
"""

import json
import multiprocessing as mp
import os
from pathlib import Path

from utils.common import (
    IMAGE_EXTS, save_json, Timer,
    print_step_banner, print_summary, setup_logger,
    is_numeric_text, fix_bbox,
    collect_images,
)


def _quad_to_xyxy(quad: list) -> list[int]:
    """4 corner points (PaddleOCR format) -> [x1,y1,x2,y2]."""
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def _extract_numbers_from_image(ocr_engine, img_path: Path) -> list[dict]:
    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Cannot read image: {img_path}")

    results = ocr_engine.predict(img)
    numbers = []

    for res in results:
        texts = res.get("rec_texts", []) if hasattr(res, "get") else res["rec_texts"]
        polys = res.get("rec_polys", None) if hasattr(res, "get") else res["rec_polys"]
        if polys is None:
            polys = res["dt_polys"]

        for text, quad in zip(texts, polys):
            if is_numeric_text(text):
                quad_list = quad.tolist() if hasattr(quad, "tolist") else quad
                bbox = fix_bbox(_quad_to_xyxy(quad_list))
                numbers.append({"text": text, "bbox": bbox})

    return numbers


# ─── CHILD PROCESS: PaddleOCR for one image, result written to a JSON file ───
# (a native crash only kills this process, not the parent)

def _engine_kwargs() -> dict:
    """Extra PaddleOCR arguments from PADDLE_ENGINE_KWARGS in config/settings.py, e.g.
    PADDLE_ENGINE_KWARGS = {"enable_mkldnn": False}. Use it when Paddle crashes natively ("Unknown exception");
    find working arguments with diag_paddle.py. Default: none."""
    try:
        import config.settings as _s
        return dict(getattr(_s, "PADDLE_ENGINE_KWARGS", {}) or {})
    except Exception:
        return {}


def _worker_process_one_image(img_path_str: str, lang: str, result_path_str: str):
    from paddleocr import PaddleOCR
    img_path = Path(img_path_str)
    ocr_engine = PaddleOCR(lang=lang, **_engine_kwargs())
    numbers = _extract_numbers_from_image(ocr_engine, img_path)
    Path(result_path_str).write_text(json.dumps(numbers, ensure_ascii=False), encoding="utf-8")


def _run_one_image_isolated(img_path: Path, lang: str, tmp_dir: Path, timeout_sec: int = 120):
    """OCR one image in its own process. -> (numbers, error_message).
    A crash / timeout of the child gives numbers=None and a message; nothing is raised in the parent."""
    result_path = tmp_dir / f"_paddle_result_{os.getpid()}_{img_path.stem}.json"
    if result_path.exists():
        result_path.unlink()

    ctx = mp.get_context("spawn")  # spawn is safer than fork with GPU/CUDA
    proc = ctx.Process(target=_worker_process_one_image,
                        args=(str(img_path), lang, str(result_path)))
    proc.start()
    proc.join(timeout=timeout_sec)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        return None, f"timeout after {timeout_sec}s (probably hung)"

    if proc.exitcode != 0:
        return None, _crash_message(proc.exitcode)

    if not result_path.exists():
        return None, "child process exited with code 0 but wrote no result file (unexpected)"

    try:
        numbers = json.loads(result_path.read_text(encoding="utf-8"))
        return numbers, None
    finally:
        result_path.unlink(missing_ok=True)


def _crash_message(exitcode) -> str:
    return f"child process exited with code {exitcode} (native crash / OOM)"


# ─── REUSABLE WORKER: model loaded once for many images, crashes still isolated ──

def _restart_every_default() -> int:
    """Images per worker before it is restarted: PADDLE_RESTART_EVERY in config/settings.py (1 = old behaviour)."""
    try:
        import config.settings as _s
        return max(int(getattr(_s, "PADDLE_RESTART_EVERY", 25)), 1)
    except Exception:
        return 25


def _worker_loop(conn, lang: str):
    """Long-lived child: load PaddleOCR once, then process the images received through the pipe."""
    try:
        from paddleocr import PaddleOCR
        engine = PaddleOCR(lang=lang, **_engine_kwargs())
    except Exception as exc:
        conn.send(("init_error", f"{type(exc).__name__}: {exc}"))
        raise
    conn.send(("ready", None))
    while True:
        try:
            job = conn.recv()
        except EOFError:
            break
        if job is None:
            break
        try:
            conn.send(("ok", _extract_numbers_from_image(engine, Path(job))))
        except Exception as exc:  # ordinary Python error: report it, the engine is still usable
            conn.send(("err", f"{type(exc).__name__}: {exc}"))


class _WorkerFailed(Exception):
    pass


class _PaddleWorker:
    """Manages one child process holding a PaddleOCR engine. Crash / hang -> only the current image is skipped
    and the worker restarts on the next image. After `restart_every` images it is restarted on purpose
    (frees Paddle memory)."""

    def __init__(self, lang: str, timeout_sec: int, restart_every: int, startup_timeout_sec: int = 600):
        self.lang, self.timeout, self.restart_every = lang, timeout_sec, restart_every
        self.startup_timeout = startup_timeout_sec
        self.proc = None
        self.conn = None
        self.handled = 0

    def _kill(self):
        if self.proc is not None and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(10)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join()
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
        self.proc = self.conn = None

    def _reap_exitcode(self):
        code = None
        if self.proc is not None:
            self.proc.join(5)
            code = self.proc.exitcode
        self._kill()
        return code

    def _recv(self, timeout: float):
        try:
            if not self.conn.poll(timeout):
                self._kill()
                raise _WorkerFailed(f"timeout after {timeout}s (probably hung)")
            return self.conn.recv()
        except (EOFError, ConnectionError, OSError):
            raise _WorkerFailed(_crash_message(self._reap_exitcode()))

    def _start(self):
        ctx = mp.get_context("spawn")  # spawn is safer than fork with GPU/CUDA
        parent, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_loop, args=(child, self.lang), daemon=True)
        self.proc.start()
        child.close()
        self.conn, self.handled = parent, 0
        kind, payload = self._recv(self.startup_timeout)
        if kind != "ready":
            self._kill()
            raise _WorkerFailed(f"could not initialise PaddleOCR: {payload}")

    def process(self, img_path: Path):
        """-> (numbers, error_message), like _run_one_image_isolated."""
        try:
            if self.proc is None:
                self._start()
            try:
                self.conn.send(str(img_path))
            except (BrokenPipeError, ConnectionError, OSError):
                raise _WorkerFailed(_crash_message(self._reap_exitcode()))
            kind, payload = self._recv(self.timeout)
        except _WorkerFailed as exc:
            return None, str(exc)
        self.handled += 1
        if self.handled >= self.restart_every:
            self.close()
        if kind == "ok":
            return payload, None
        return None, str(payload)

    def close(self):
        if self.conn is not None:
            try:
                self.conn.send(None)
            except (BrokenPipeError, ConnectionError, OSError):
                pass
            if self.proc is not None:
                self.proc.join(15)
        self._kill()


def run(
    input_dir:      Path,
    output_dir:     Path,
    lang:           str  = "vi",
    use_angle_cls:  bool = True,      # kept for compatibility; PaddleOCR 3.x configures this itself
    supported_exts: set  = None,
    skip_existing:  bool = True,
    log_path:       Path | None = None,
    isolate_per_image: bool = True,   # run OCR in a child process (safe against native crashes)
    timeout_sec:    int  = 120,       # an image taking longer is considered hung and skipped
    restart_every:  int | None = None,  # images per worker (None: PADDLE_RESTART_EVERY, 1: new process per image)
) -> dict:
    """Extract numbers from the page images with PaddleOCR. -> {"success", "error", "skipped"}."""
    log = setup_logger("paddle_numbers", log_path)
    print_step_banner(2, "PADDLE OCR – numbers + bbox for the whole page")

    output_dir.mkdir(parents=True, exist_ok=True)
    images = collect_images(input_dir, supported_exts or IMAGE_EXTS)

    if not images:
        log.warning("No images found in: %s", input_dir)
        return {"success": 0, "error": 0, "skipped": 0}

    log.info("Images: %d", len(images))

    success = error = skipped = 0
    timer = Timer()

    if isolate_per_image:
        if restart_every is None:
            restart_every = _restart_every_default()
        worker = None if restart_every <= 1 else _PaddleWorker(lang, timeout_sec, restart_every)
        if worker is None:
            log.info("ISOLATED mode, one process per image - slower, but a native crash on one image "
                     "does not bring down the pipeline.")
        else:
            log.info("ISOLATED mode with a reusable worker (restarted every %d images or after a crash/hang) "
                     "- faster, and a native crash on one image still does not bring down the pipeline.",
                     restart_every)
        tmp_dir = output_dir / "_tmp_isolated"
        if worker is None:
            tmp_dir.mkdir(exist_ok=True)

        try:
            for i, img_path in enumerate(images, 1):
                out_path = output_dir / (img_path.stem + ".json")
                if skip_existing and out_path.exists():
                    log.info("[%d/%d] SKIP  %s", i, len(images), img_path.name)
                    skipped += 1
                    continue

                log.info("[%d/%d] PADDLE %s", i, len(images), img_path.name)
                t_img = Timer()
                if worker is None:
                    numbers, err = _run_one_image_isolated(img_path, lang, tmp_dir, timeout_sec)
                else:
                    numbers, err = worker.process(img_path)
                if err is not None:
                    log.error("       ✖  SKIPPED (pipeline continues): %s", err)
                    error += 1
                    save_json({"ocr": []}, out_path)  # empty file so step 3 does not report a missing file
                    continue

                save_json({"ocr": numbers}, out_path)
                log.info("       → %d numbers found (%s)", len(numbers), t_img.elapsed_str())
                success += 1
        finally:
            if worker is not None:
                worker.close()

        try:
            tmp_dir.rmdir()
        except OSError:
            pass  # missing or not empty: harmless

    else:
        # in-process mode (fastest, but a native crash on one image kills the pipeline)
        log.info("Initialising PaddleOCR (lang=%s) …", lang)
        from paddleocr import PaddleOCR
        ocr_engine = PaddleOCR(lang=lang, **_engine_kwargs())
        log.info("PaddleOCR ready")

        for i, img_path in enumerate(images, 1):
            out_path = output_dir / (img_path.stem + ".json")
            if skip_existing and out_path.exists():
                log.info("[%d/%d] SKIP  %s", i, len(images), img_path.name)
                skipped += 1
                continue
            log.info("[%d/%d] PADDLE %s", i, len(images), img_path.name)
            try:
                numbers = _extract_numbers_from_image(ocr_engine, img_path)
                save_json({"ocr": numbers}, out_path)
                log.info("       → %d numbers found", len(numbers))
                success += 1
            except Exception as exc:
                log.error("       ✖  %s", exc)
                error += 1

    print_summary(success, len(images) - skipped, timer.elapsed_str())
    return {"success": success, "error": error, "skipped": skipped}
