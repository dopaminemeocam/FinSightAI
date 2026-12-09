r"""
diag_paddle.py - find a PaddleOCR configuration that works when step 2 reports "Unknown exception" / a native crash.
    py -3.10 tools/diag_paddle.py "C:\path\new_failing_image.png" "C:\path\old_working_image.png"
Every variant runs in its OWN PROCESS (a crash does not stop this script) and a result table is printed.
Give 2 images - a NEW one that fails and an OLD one that used to work - to tell image problems from environment problems.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = r'''
import sys, json
img_path, kwargs, max_side = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
import cv2
from paddleocr import PaddleOCR
img = cv2.imread(img_path)
if img is None:
    print("CANNOT READ IMAGE"); sys.exit(3)
if max_side and max(img.shape[:2]) > max_side:
    sc = max_side / max(img.shape[:2])
    img = cv2.resize(img, (int(img.shape[1] * sc), int(img.shape[0] * sc)))
ocr = PaddleOCR(lang="vi", **kwargs)
res = ocr.predict(img)
n = 0
for r in res:
    n += len(r.get("rec_texts", []) if hasattr(r, "get") else [])
print("OK text_lines=%d size_sent=%dx%d" % (n, img.shape[1], img.shape[0]))
'''

PIPELINE_ENV = {"FLAGS_use_mkldnn": "0", "FLAGS_call_stack_level": "0"}     # what main.py set with PADDLE_DISABLE_MKLDNN

VARIANTS = [   # (name, PaddleOCR arguments, max long side, extra environment variables)
    ("0. OLD PIPELINE FLAGS (FLAGS_use_mkldnn=0)", {}, 0, PIPELINE_ENV),
    ("1. default, no flags", {}, 0, {}),
    ("2. oneDNN off via argument", {"enable_mkldnn": False}, 0, {}),
    ("3. no orientation/unwarping", {"use_doc_orientation_classify": False, "use_doc_unwarping": False,
                                     "use_textline_orientation": False}, 0, {}),
    ("4. oneDNN off + no orientation/unwarping", {"enable_mkldnn": False, "use_doc_orientation_classify": False,
                                                 "use_doc_unwarping": False, "use_textline_orientation": False}, 0, {}),
    ("5. force CPU", {"device": "cpu"}, 0, {}),
    ("6. downscale (long side 2000 px)", {}, 2000, {}),
]
QUICK = {"0", "1"}


def versions():
    code = ("import importlib\nfor m in ('paddle','paddleocr','paddlex','numpy','cv2','PIL'):\n"
            "    try:\n        print(m, importlib.import_module(m).__version__)\n"
            "    except Exception as e:\n        print(m, 'ERROR:', type(e).__name__)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    return r.stdout.strip()


def run_variant(img, kwargs, max_side, env_extra=None, timeout=420):
    t0 = time.time()
    env = dict(os.environ)
    env.pop("FLAGS_use_mkldnn", None)          # do not inherit the flag from the current shell
    env.update(env_extra or {})
    try:
        r = subprocess.run([sys.executable, "-c", CODE, img, json.dumps(kwargs), str(max_side)],
                           capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return False, f"timeout {timeout}s", time.time() - t0
    out = (r.stdout.strip().splitlines() or [""])[-1]
    if r.returncode == 0 and out.startswith("OK"):
        return True, out, time.time() - t0
    err = (r.stderr.strip().splitlines() or ["(no message)"])[-1]
    return False, f"code {r.returncode}: {err[:110]}", time.time() - t0


def main():
    quick = "--quick" in sys.argv
    imgs = [a for a in sys.argv[1:] if not a.startswith("--") and Path(a).exists()]
    if not imgs:
        sys.exit('Usage: py -3.10 tools/diag_paddle.py "image_1.png" ["image_2.png" ...] [--quick]\n'
                 '  --quick: only variants 0 and 1 (about 2-3 minutes)')
    variants = [v for v in VARIANTS if (not quick or v[0].split(".")[0] in QUICK)]
    print("Library versions:\n" + versions() + "\n")
    summary = {}
    for img in imgs:
        print(f"=== Image: {img}")
        try:
            import cv2
            im = cv2.imread(img)
            print(f"    size: {im.shape[1]}x{im.shape[0]} px")
        except Exception:
            pass
        for name, kw, ms, env in variants:
            ok, msg, dt = run_variant(img, kw, ms, env)
            summary[(img, name)] = ok
            print(f"  {'✔' if ok else '✖'} {name:<46} {dt:5.0f}s  {msg}")
    print("\nCONCLUSION")
    for name, kw, ms, env in variants:
        res = [summary[(i, name)] for i in imgs]
        print(f"  {name:<46} " + " | ".join("works" if r else "FAILS" for r in res))
    pipe = all(summary[(i, variants[0][0])] for i in imgs)
    plain = all(summary[(i, v[0])] for i in imgs for v in variants if v[0].startswith("1."))
    if not pipe and plain:
        print("\n>>> CONFIRMED: the FLAGS_use_mkldnn=0 flag causes the error (Paddle works without it). "
              "Keep PADDLE_DISABLE_MKLDNN = False (the default).")
    elif pipe:
        print("\n>>> The pipeline flags do NOT cause the error here; the cause is elsewhere (share the full output).")
    good = [(n, kw, ms) for n, kw, ms, env in variants if not env and all(summary[(i, n)] for i in imgs)]
    if good:
        n, kw, ms = good[0]
        print(f"\nFirst variant that works on every image: {n}")
        if kw:
            print(f"-> add to config\\settings.py:  PADDLE_ENGINE_KWARGS = {kw!r}")
        if ms:
            print(f"-> images must be downscaled (long side {ms} px): step 2 needs a change "
                  "(coordinates must be scaled back to the original image)")
    else:
        print("\nNo variant works on every image: the ENVIRONMENT is the problem (paddle/numpy versions...). "
              "Share the full output above.")


if __name__ == "__main__":
    main()
