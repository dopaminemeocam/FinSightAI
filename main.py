"""
main.py - BCTC pipeline: one financial report (PDF or page images) -> one complete Markdown file
          (+ per-report JSON of the normalised tables).

ONE command runs steps 1 -> 9:
  (0) --pdf : PDF -> one image per page in the input folder (optional)
   1 Surya OCR -> 2 Paddle numbers -> 3 Merger -> 4 YOLO table detection -> 5 table structure (TATR)
   -> 6 Match (table cells + outside text) -> 7 per-page Markdown
   -> 8 Score (+ TEDS for tables) -> LLM fix (tables: TEXT only, numbers locked) -> score again
        -> MERGE tables + outside text into one complete markdown     => output_base/final_reports/<REPORT>.md
   -> 9 Consolidate per report (JSON of all tables, notes included)   => output_base/09_consolidated_reports
  10 (TOGGLE, OFF by default) clean the numbers of the 3 core statements using y coordinates / LLM / vision
        => enable with --step10 (or --steps 10)                       => output_base/10_*
        + merge the clean tables into the complete report             => output_base/final_reports_clean/<REPORT>.md

Examples:
  py -3.10 main.py --pdf BCTC.pdf --company FPT --report Q1 --year 2025   # one report -> steps 1..9
  py -3.10 main.py                                                        # images already in INPUT_DIR
  py -3.10 main.py --step10                                               # + step 10 (y coordinates, no API)
  py -3.10 main.py --step10 --step10-mode vision --step10-model qwen/qwen3.8-27b
  py -3.10 main.py --from-step 6                                          # re-run steps 6..9
  py -3.10 main.py --no-llm                                               # step 8 without LLM
  py -3.10 main.py --ocr surya                                            # Surya only (steps 2-3 skipped)

OCR mode (--ocr, default from OCR_MODE in config/settings.py = "hybrid"):
  hybrid : Surya text + PP-OCRv5 numbers (steps 1, 2, 3) - Surya was best on text, PP-OCRv5 best on numbers
  surya  : Surya only; steps 2-3 are skipped and step 6 reads 01_surya_ocr directly.
           On the 1,000 table images of the evaluation set Surya-only scored a higher table TEDS than hybrid (0.916 vs 0.872).

Step 8 uses the model(s) marked "default": true in config/llm_models.json. Without an API key it runs without the LLM
(the complete markdown is still built from the OCR) and does NOT stop the pipeline.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config.settings as _settings  # noqa: E402

# Paddle flags must be set BEFORE steps 1-5 import paddle (step 2's child processes inherit them).
# oneDNN is NOT disabled by default: on the tested machine (Paddle 3.0.0) FLAGS_use_mkldnn=0 made Paddle crash/hang
# ("RuntimeError: Unknown exception" in step 2). Set PADDLE_DISABLE_MKLDNN = True in settings if a machine needs it.
if getattr(_settings, "PADDLE_DISABLE_MKLDNN", False):
    os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_call_stack_level"] = "0"

from config.settings import (  # noqa: E402
    INPUT_DIR, OUTPUT_BASE_DIR,
    GPU_DEVICE, BATCH_SIZE, USE_FLOAT16,
    SURYA_SINGLE_FILE,
    PADDLE_LANG, PADDLE_USE_ANGLE_CLS,
    MERGER_ROW_TOLERANCE, MERGER_MIN_BBOX_AREA,
    YOLO_MODEL_PATH, YOLO_CONF_THRESH, YOLO_IOU_THRESH, YOLO_DEVICE,
    TABLE_STRUCT_MODEL_PATH, TABLE_STRUCT_DEVICE, TABLE_STRUCT_SCORE_THRESH,
    MD_SKIP_EMPTY_ROWS,
    RUN_STEP_SURYA, RUN_STEP_PADDLE, RUN_STEP_MERGER,
    RUN_STEP_YOLO, RUN_STEP_STRUCTURE, RUN_STEP_MATCH, RUN_STEP_MARKDOWN,
    SKIP_EXISTING, SUPPORTED_IMAGE_EXTS,
    get_dirs,
)
from utils.common import LLM_MODELS_JSON, Timer, count_files, load_json, setup_logger  # noqa: E402

from steps import (  # noqa: E402
    step1_surya_ocr,
    step2_paddle_numbers,
    step3_merger,
    step4_yolo_detect,
    step5_table_structure,
    step6_match,
    step7_markdown,
)

# Steps 8, 9, 10 default on/off (can be set in config/settings.py; these values are used if missing)
RUN_STEP_POSTPROCESS = getattr(_settings, "RUN_STEP_POSTPROCESS", True)
RUN_STEP_CONSOLIDATE = getattr(_settings, "RUN_STEP_CONSOLIDATE", True)
RUN_STEP_LLM_CLEANUP = getattr(_settings, "RUN_STEP_LLM_CLEANUP", False)    # step 10: OFF by default
OCR_MODE = getattr(_settings, "OCR_MODE", "hybrid")                          # "hybrid" | "surya"
OCR_MODES = ("hybrid", "surya")

STEP_NAMES = {
    1: "Surya OCR", 2: "Paddle Numbers", 3: "Merger", 4: "YOLO Detect", 5: "Table Structure",
    6: "Match", 7: "Markdown (Layout)", 8: "Postprocess (LLM)", 9: "Consolidate", 10: "Number cleanup",
}


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Financial pipeline - one report (PDF/images) -> one complete markdown (steps 1..9; step 10 optional)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--steps", nargs="+", type=int, choices=list(range(1, 11)),
        help="run only these steps (default: 1..9; step 10 only with --step10 or --steps 10)",
    )
    parser.add_argument("--from-step", type=int, choices=list(range(1, 10)), default=None,
                        help="run from this step to step 9 (e.g. --from-step 6)")
    parser.add_argument("--input", type=Path, default=None, help="override INPUT_DIR (input images folder)")
    parser.add_argument("--output", type=Path, default=None, help="override OUTPUT_BASE_DIR (output root folder)")
    parser.add_argument("--ocr", choices=OCR_MODES, default=None,
                        help=f"OCR mode: hybrid = Surya text + PP-OCRv5 numbers (steps 1-3); "
                             f"surya = Surya only, steps 2-3 skipped (default from settings: {OCR_MODE})")
    parser.add_argument("--no-skip", action="store_true",
                        help="re-run even if output files exist (ignore SKIP_EXISTING)")

    g = parser.add_argument_group("PDF input (step 0, optional)")
    g.add_argument("--pdf", type=Path, default=None, help="PDF of one financial report -> page images in --input")
    g.add_argument("--company", help="company code, e.g. FPT (required with --pdf)")
    g.add_argument("--report", help="report type, e.g. Q1, Q2, Q3, Q4, CN (required with --pdf)")
    g.add_argument("--year", help="year, e.g. 2025 (required with --pdf)")
    g.add_argument("--dpi", type=int, default=300)
    g.add_argument("--first-page", type=int, default=None)
    g.add_argument("--last-page", type=int, default=None)

    g = parser.add_argument_group("Step 8: score -> LLM fix -> score again -> merge markdown")
    g.add_argument("--models", nargs="+", default=None,
                   help="only these models from config/llm_models.json (default: those with \"default\": true)")
    g.add_argument("--no-llm", action="store_true", help="no LLM (complete markdown built from the OCR)")
    g.add_argument("--gt-tables", type=Path, default=None, help="ground-truth table JSON folder (for TEDS)")
    g.add_argument("--gt-text", type=Path, default=None,
                   help="ground-truth <page>.txt folder for outside text (for CER/WER)")
    g.add_argument("--chunk", type=int, default=40, help="cells/lines per LLM call (lower it on token limits)")
    g.add_argument("--pages", nargs="+", default=None,
                   help="only these pages in step 8 (exact names, e.g. FPT_Q1_2025_5 FPT_Q1_2025_6)")

    g = parser.add_argument_group("Step 9: consolidate")
    g.add_argument("--core-only", action="store_true", help="keep only the 3 core statements")

    g = parser.add_argument_group("Step 10 (TOGGLE, OFF by default): clean the 3 core statements")
    g.add_argument("--step10", action="store_true", help="enable step 10")
    g.add_argument("--step10-mode", choices=["geometry", "vision", "text"], default="geometry",
                   help="geometry: rebuild rows from y coordinates, no API (default)\n"
                        "vision  : a vision model reads the table images (API key needed)\n"
                        "text    : an LLM reads the OCR text (API key needed)")
    g.add_argument("--step10-provider", default="groq", help="openrouter | groq | ollama | custom (vision/text)")
    g.add_argument("--step10-model", default="qwen/qwen3.8-27b", help="model name (vision/text)")
    return parser.parse_args(argv)


# ─── STEP 0: PDF INPUT ────────────────────────────────────────────────────────

def convert_pdf_input(args, input_dir: Path) -> None:
    """PDF -> <company>_<report>_<year>_<page>.png in input_dir."""
    missing = [n for n in ("company", "report", "year") if not getattr(args, n)]
    if missing:
        sys.exit(f"❌ --pdf also needs: {', '.join('--' + m for m in missing)}")
    if not args.pdf.exists():
        sys.exit(f"❌ PDF not found: {args.pdf}")
    from tools import pdf_to_pipeline_input as p2i
    print(f"📄 Step 0: PDF -> images ({args.pdf.name}) ...")
    ok, msg = p2i.convert_one_pdf(args.pdf, args.company, args.report, args.year, input_dir,
                                  args.dpi, args.first_page, args.last_page)
    print(("  ✔ " if ok else "  ❌ ") + msg)
    if not ok:
        sys.exit(1)


# ─── STEPS 8-10 ───────────────────────────────────────────────────────────────

def run_step8(args, dirs: dict, input_dir: Path, output_base: Path) -> dict:
    from steps import step8_postprocess
    models_cfg = LLM_MODELS_JSON
    no_llm, names = args.no_llm, None
    if not no_llm:
        names = args.models or step8_postprocess.default_model_names(models_cfg)
        missing = step8_postprocess.models_missing_keys(models_cfg, names) if names else []
        if not names or len(missing) == len(names):
            print(f"⚠  Step 8: no API key for model {missing or '(no model)'} -> running WITHOUT the LLM "
                  f"(complete markdown built from the OCR). Set the environment variable and re-run to fix text.")
            no_llm, names = True, None
        elif missing:
            print(f"⚠  Step 8: skipping models without an API key: {missing}")
            names = [n for n in names if n not in missing]
    return step8_postprocess.run(
        cells_dir=dirs["matched"], outside_dir=dirs["outside"], images_dir=input_dir,
        crops_dir=dirs["crops"], yolo_dir=dirs["yolo"], out_dir=output_base / "08_postprocess",
        models_config=models_cfg, models=names, gt_tables=args.gt_tables, gt_text=args.gt_text,
        chunk=args.chunk, pages_filter=args.pages, no_llm=no_llm, final_dir=output_base / "final_reports",
    )


def run_step9(args, output_base: Path) -> dict:
    from steps import step9_consolidate
    r9 = step9_consolidate.run(output_base, output_base / "09_consolidated_reports", core_only=args.core_only)
    return {"success": r9.get("n_files", 0), "error": 0, "skipped": 0, **r9}


def _step10_command(args, in_dir: Path, output_base: Path) -> tuple[list[str], Path]:
    """The step 10 command line for the chosen mode (same commands as used in the experiments)."""
    py = sys.executable
    if args.step10_mode == "geometry":
        out = output_base / "10_llm_clean"
        return [py, "-m", "steps.step10_llm_cleanup", "--in", str(in_dir), "--out", str(out), "--no-llm"], out
    if args.step10_mode == "vision":
        out = output_base / "10_vision"
        return [py, "-m", "steps.step10_vision", "--in", str(in_dir), "--pipeline-output", str(output_base),
                "--out", str(out), "--provider", args.step10_provider, "--model", args.step10_model,
                "--max-tokens", "10000", "--repair"], out
    out = output_base / "10_llm_text"
    return [py, "-m", "steps.step10_llm_cleanup", "--in", str(in_dir), "--out", str(out),
            "--provider", args.step10_provider, "--model", args.step10_model, "--no-geometry",
            "--reasoning-effort", "none", "--max-tokens", "10000", "--chunk-rows", "15", "--sleep", "5"], out


def run_step10(args, output_base: Path, input_dir: Path) -> dict:
    """Run step 10 in its own process, then build the complete report with the clean tables (step 11)."""
    print(f"\n▶ Step 10 ({args.step10_mode})")
    in_dir = output_base / "09_consolidated_reports"
    if not in_dir.exists() or not any(in_dir.glob("*.json")):
        print(f"❌ Step 10 needs the step 9 output in {in_dir} (run step 9 first)")
        return {"success": 0, "error": 1, "skipped": 0}
    cmd, out = _step10_command(args, in_dir, output_base)
    print("  $ " + " ".join(cmd))
    ok = subprocess.run(cmd, cwd=str(ROOT)).returncode == 0
    result = {"success": int(ok), "error": int(not ok), "skipped": 0, "out": str(out)}
    if ok:
        # replace the 3 core statements of the complete report with the clean tables
        try:
            from steps import step11_final
            fc = step11_final.build(output_base, out, output_base / "final_reports_clean",
                                    images_dir=input_dir, step9_dir=in_dir)
            result["final_clean"] = fc
            print(f"  ✔ Complete report with clean tables: {output_base / 'final_reports_clean'} "
                  f"({fc['replaced_tables']} tables replaced, {fc['dropped_tables']} duplicates dropped)")
        except Exception as e:
            print(f"  ⚠ Could not build the report with clean tables: {e}")
    return result


# ─── STEP TABLE ───────────────────────────────────────────────────────────────

def _yolo_device(device: str) -> str:
    """'0' -> 'cuda:0'; 'cpu' / 'cuda:N' unchanged."""
    return f"cuda:{device}" if device.isdigit() else device


def ocr_mode(args) -> str:
    """--ocr if given, otherwise OCR_MODE from settings."""
    mode = getattr(args, "ocr", None) or OCR_MODE
    if mode not in OCR_MODES:
        sys.exit(f"❌ Unknown OCR mode {mode!r} (use one of {', '.join(OCR_MODES)})")
    return mode


def build_steps(args, dirs: dict, input_dir: Path, output_base: Path, skip: bool) -> dict:
    """{step number: function that runs it}. Module attributes are looked up at call time (tests patch them)."""
    logs = dirs["logs"]
    # OCR used by step 6: merged Surya + PP-OCRv5 (hybrid) or the Surya lines directly (surya)
    ocr_dir = dirs["surya"] if ocr_mode(args) == "surya" else dirs["merged"]
    return {
        1: lambda: step1_surya_ocr.run(
            input_dir=input_dir, output_dir=dirs["surya"], gpu_device=GPU_DEVICE, batch_size=BATCH_SIZE,
            use_float16=USE_FLOAT16, supported_exts=SUPPORTED_IMAGE_EXTS, single_file=SURYA_SINGLE_FILE,
            skip_existing=skip, log_path=logs / "step1_surya.log"),
        2: lambda: step2_paddle_numbers.run(
            input_dir=input_dir, output_dir=dirs["paddle"], lang=PADDLE_LANG, use_angle_cls=PADDLE_USE_ANGLE_CLS,
            supported_exts=SUPPORTED_IMAGE_EXTS, skip_existing=skip, log_path=logs / "step2_paddle.log"),
        3: lambda: step3_merger.run(
            surya_dir=dirs["surya"], paddle_dir=dirs["paddle"], output_dir=dirs["merged"],
            row_tolerance=MERGER_ROW_TOLERANCE, min_bbox_area=MERGER_MIN_BBOX_AREA,
            skip_existing=skip, log_path=logs / "step3_merger.log"),
        4: lambda: step4_yolo_detect.run(
            input_dir=input_dir, output_dir=dirs["yolo"], crops_dir=dirs["crops"], model_path=YOLO_MODEL_PATH,
            conf_thresh=YOLO_CONF_THRESH, iou_thresh=YOLO_IOU_THRESH, device=_yolo_device(YOLO_DEVICE),
            supported_exts=SUPPORTED_IMAGE_EXTS, skip_existing=skip, log_path=logs / "step4_yolo.log"),
        5: lambda: step5_table_structure.run(
            crops_dir=dirs["crops"], output_dir=dirs["structure"], model_path=TABLE_STRUCT_MODEL_PATH,
            device=TABLE_STRUCT_DEVICE, score_thresh=TABLE_STRUCT_SCORE_THRESH,
            skip_existing=skip, log_path=logs / "step5_structure.log"),
        6: lambda: step6_match.run(
            structure_dir=dirs["structure"], merged_ocr_dir=ocr_dir, yolo_detect_dir=dirs["yolo"],
            output_cells_dir=dirs["matched"], output_outside_dir=dirs["outside"],
            skip_existing=skip, log_path=logs / "step6_match.log"),
        7: lambda: step7_markdown.run(
            cells_dir=dirs["matched"], output_dir=dirs["markdown"], outside_dir=dirs["outside"],
            images_dir=input_dir, skip_empty_rows=MD_SKIP_EMPTY_ROWS,
            skip_existing=skip, log_path=logs / "step7_markdown.log"),
        8: lambda: run_step8(args, dirs, input_dir, output_base),
        9: lambda: run_step9(args, output_base),
        10: lambda: run_step10(args, output_base, input_dir),
    }


def resolve_steps(args) -> dict:
    """Which steps run. Default 1..9 from settings; step 10 ONLY with --step10 or --steps 10."""
    step_flags = {
        1: RUN_STEP_SURYA, 2: RUN_STEP_PADDLE, 3: RUN_STEP_MERGER, 4: RUN_STEP_YOLO,
        5: RUN_STEP_STRUCTURE, 6: RUN_STEP_MATCH, 7: RUN_STEP_MARKDOWN,
        8: RUN_STEP_POSTPROCESS, 9: RUN_STEP_CONSOLIDATE, 10: RUN_STEP_LLM_CLEANUP,
    }
    if args.steps:
        step_flags = {k: (k in args.steps) for k in step_flags}
    elif args.from_step:
        step_flags = {k: (v and k >= args.from_step) for k, v in step_flags.items()}
    if args.step10:
        step_flags[10] = True
    if ocr_mode(args) == "surya":           # Surya only: no PP-OCRv5 numbers, no merge
        step_flags[2] = step_flags[3] = False
    return step_flags


def resolve_dirs(output_base: Path) -> dict:
    """Output folders from settings, moved under output_base when --output overrides it."""
    dirs = {k: output_base / v.relative_to(OUTPUT_BASE_DIR) for k, v in get_dirs().items()}
    dirs.setdefault("yolo", output_base / "04_yolo_detect")
    return dirs


# ─── SUMMARY / META REPORT ────────────────────────────────────────────────────

def _pct(a: int, b: int) -> float:
    return round(a / b * 100, 2) if b > 0 else 0


def generate_meta_report(output_base: Path, results: dict, total_elapsed: float, input_dir: Path,
                         steps_enabled: list, skip_existing: bool, dirs: dict, ocr: str = "hybrid") -> None:
    """Write pipeline_meta_report.json summarising the whole run (steps 1..10)."""
    report_path = output_base / "pipeline_meta_report.json"
    total_images = len(list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png")))
    n_crops = count_files(dirs["crops"], "*.jpg")
    n_structure = count_files(dirs["structure"])

    valid_tables = empty_tables = 0
    if dirs["matched"].exists():
        for cell_file in dirs["matched"].glob("*.json"):
            if "_no_tables" in cell_file.stem:
                continue
            try:
                has_cells = bool(load_json(cell_file).get("cells"))
            except Exception as e:  # noqa: BLE001 - a broken file must not stop the summary
                print(f"⚠  Could not read {cell_file.name}: {e}")
                continue
            valid_tables += has_cells
            empty_tables += not has_cells
    pages_without_tables = count_files(dirs["matched"], "*_no_tables.json")

    final_dir = output_base / "final_reports"
    report = {
        "pipeline_info": {
            "execution_time": total_elapsed,
            "execution_time_str": f"{total_elapsed:.2f}s" if total_elapsed < 60 else f"{total_elapsed/60:.1f}m",
            "timestamp": datetime.now().isoformat(),
            "input_dir": str(input_dir),
            "output_dir": str(output_base),
            "steps_enabled": steps_enabled,
            "ocr_mode": ocr,
            "skip_existing": skip_existing,
        },
        "step_results": results,
        "statistics": {
            "total_images": total_images,
            "surya_ocr": count_files(dirs["surya"]),
            "paddle_numbers": count_files(dirs["paddle"]),
            "merged_ocr": count_files(dirs["merged"]),
            "table_crops": n_crops,
            "structure_detected": n_structure,
            "tables_matched": count_files(dirs["matched"]),
            "valid_tables": valid_tables,
            "empty_tables": empty_tables,
            "pages_without_tables": pages_without_tables,
            "outside_text_files": count_files(dirs["outside"], "*_outside.json"),
            "markdown_outputs": count_files(dirs["markdown"], "*.md"),
            "final_reports": sorted(p.name for p in final_dir.glob("*.md")) if final_dir.exists() else [],
            "consolidated_reports": count_files(output_base / "09_consolidated_reports"),
            "step10_outputs": {d.name: count_files(d, "*_clean.json")
                               for d in sorted(output_base.glob("10_*")) if d.is_dir()},
        },
        "quality_metrics": {
            "table_detection_rate": _pct(n_structure, n_crops),
            "matching_success_rate": _pct(valid_tables, n_structure),
            "pages_without_tables": pages_without_tables,
        },
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    q = report["quality_metrics"]
    print(f"\n{'='*60}\n📊 PIPELINE META REPORT\n{'='*60}")
    print(f"  📁 Report saved: {report_path}")
    print(f"  ⏱  Total time: {report['pipeline_info']['execution_time_str']}")
    print(f"  📸 Total images: {total_images}")
    print(f"  📊 Valid tables: {valid_tables}")
    print(f"  📄 Empty tables (invalid structure): {empty_tables}")
    print(f"  📝 Pages without tables: {pages_without_tables}")
    print(f"  ✅ Table detection rate: {q['table_detection_rate']}%")
    print(f"  ✅ Matching success rate: {q['matching_success_rate']}%")
    print(f"{'='*60}\n")


def print_results(results: dict, step_flags: dict, output_base: Path, elapsed: str,
                  ocr_mode_used: str = "hybrid") -> None:
    print("\n" + "═"*62 + "\n  📊  PIPELINE RESULTS\n" + "═"*62)
    for n, name in STEP_NAMES.items():
        if n in results:
            r = results[n]
            ok, err, skp = r.get("success", 0), r.get("error", 0), r.get("skipped", 0)
            print(f"  {'✔' if err == 0 else '⚠'}  Step {n:>2} {name:<22} OK={ok:3d}  ERR={err:2d}  SKIP={skp:3d}")
        elif step_flags.get(n):
            print(f"  -  Step {n:>2} {name:<22} (did not run)")
        elif n == 10:
            print(f"  ·  Step 10 {name:<22} OFF (enable with --step10)")
        elif n in (2, 3) and ocr_mode_used == "surya":
            print(f"  ·  Step {n:>2} {name:<22} OFF (--ocr surya)")

    final_dir = output_base / "final_reports"
    if 8 in results and final_dir.exists():
        src = results[8].get("final_source", "?")
        print(f"\n  📄  Complete report : {final_dir}  (source: {'original OCR' if src == 'original' else 'LLM ' + str(src)})")
    if 9 in results:
        print(f"  🗂  Per-report JSON : {output_base / '09_consolidated_reports'}")
    if "final_clean" in results.get(10, {}):
        print(f"  ✨  Report with clean tables: {output_base / 'final_reports_clean'}")
    print(f"\n  ⏱  Total time : {elapsed}")
    print(f"  📁  Output     : {output_base}")
    print("═"*62 + "\n")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main(argv=None):
    args = parse_args(argv)
    t_global = Timer()

    input_dir = args.input or INPUT_DIR
    output_base = args.output or OUTPUT_BASE_DIR
    skip = not args.no_skip and SKIP_EXISTING

    if args.pdf:
        convert_pdf_input(args, input_dir)
    if not input_dir.exists():
        sys.exit(f"❌ Input folder does not exist: {input_dir}")

    dirs = resolve_dirs(output_base)
    log = setup_logger("pipeline", dirs["logs"] / "pipeline.log")
    step_flags = resolve_steps(args)
    enabled_steps = [k for k, v in step_flags.items() if v]
    mode = ocr_mode(args)

    print("\n" + "█"*62)
    print("█" + " "*15 + "FINANCIAL TABLE PIPELINE - BCTC EXTRACTOR" + " "*15 + "█")
    print("█"*62)
    print(f"  📂  Input   : {input_dir}")
    print(f"  📁  Output  : {output_base}")
    print(f"  🔤  OCR     : {mode}" + ("  (Surya text + PP-OCRv5 numbers)" if mode == "hybrid" else "  (Surya only, steps 2-3 skipped)"))
    print(f"  🔄  Steps   : {enabled_steps}" + ("" if step_flags[10] else "   (step 10: OFF - enable with --step10)"))
    print(f"  ⏭  Skip existing: {skip}")
    print("█"*62 + "\n")

    results = {}
    for n, run_step in build_steps(args, dirs, input_dir, output_base, skip).items():
        if step_flags[n]:
            results[n] = run_step()
        else:
            log.info("⏭  Skipping step %d (%s)%s", n, STEP_NAMES[n], " - enable with --step10" if n == 10 else "")

    elapsed = t_global.elapsed_str()
    print_results(results, step_flags, output_base, elapsed, mode)
    generate_meta_report(output_base, results, t_global.elapsed(), input_dir, enabled_steps, skip, dirs, mode)
    log.info("Pipeline finished (%s)", elapsed)
    return results


if __name__ == "__main__":
    main()
