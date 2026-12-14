"""
webapp/run_job.py - run the pipeline (main.py) for one web-demo job.

config/settings.py is not edited: this file only overrides the input/output paths (and looks for the model
files if the paths in settings do not exist) BEFORE importing main, then calls main.main().

    python webapp/run_job.py --job-dir webapp/jobs/<id> [--llm] [--ocr surya]

NOTE: all logic lives in main() + `if __name__ == "__main__"`. Step 2 runs Paddle in "spawn" child processes,
which re-import this file; code at module level would make every child process re-run the whole pipeline.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def resolve_model(configured, env_name: str, filename: str, label: str) -> Path:
    """Order: environment variable -> path in settings -> usual folders next to the pipeline."""
    candidates = []
    if os.environ.get(env_name):
        candidates.append(Path(os.environ[env_name]))
    candidates += [Path(configured), ROOT / filename, ROOT / "models" / filename,
                   ROOT / "weights" / filename, ROOT.parent / filename]
    for c in candidates:
        if c.exists():
            return c
    print(f"❌ {label} not found ({filename}). Tried:")
    for c in candidates:
        print(f"   - {c}")
    print(f"   Copy the file into {ROOT} or set the environment variable {env_name}=<path>.")
    sys.exit(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", type=Path, required=True)
    ap.add_argument("--llm", action="store_true", help="enable LLM text fixing in step 8 (needs GROQ_API_KEY)")
    ap.add_argument("--ocr", choices=["hybrid", "surya"], default=None,
                    help="OCR mode (default: OCR_MODE in config/settings.py = hybrid)")
    args = ap.parse_args()

    import config.settings as S

    S.INPUT_DIR = args.job_dir / "input"
    S.OUTPUT_BASE_DIR = args.job_dir / "output"
    S.SKIP_EXISTING = False
    S.YOLO_MODEL_PATH = resolve_model(S.YOLO_MODEL_PATH, "YOLO_MODEL_PATH", "best_model.pt", "YOLO model")
    S.TABLE_STRUCT_MODEL_PATH = resolve_model(S.TABLE_STRUCT_MODEL_PATH, "TABLE_STRUCT_MODEL_PATH",
                                              "model_39_VietFinTab.pth", "table structure model")
    S.OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

    import main as pipeline_main  # import AFTER overriding the settings

    argv = ["--no-skip"]
    if not args.llm:
        argv.append("--no-llm")
    if args.ocr:
        argv += ["--ocr", args.ocr]
    pipeline_main.main(argv)


if __name__ == "__main__":
    main()
