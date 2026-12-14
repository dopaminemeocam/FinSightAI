"""So sánh TEDS cho Surya-only, PaddleOCR-only và Hybrid OCR, theo một hoặc nhiều ngưỡng TATR.

Chạy từ thư mục gốc project. Bộ validation gồm ảnh crop sẵn từng bảng (1 bảng/ảnh),
khớp tên với JSON ground-truth trong validation/labels/.

Ví dụ (chạy cả hai ngưỡng trong một lần, OCR chỉ chạy một lần):
  py -3.10 tools/run_teds_ocr_comparison.py ^
    --val-images validation\\validation\\images ^
    --gt validation\\validation\\labels ^
    --out teds_ocr_comparison ^
    --score-thresh 0.3 0.5

Ngưỡng TATR (--score-thresh) là ngưỡng tin cậy khi SUY LUẬN: TATR chỉ giữ các hàng, cột,
ô gộp có score >= ngưỡng rồi mới dựng lưới ô. Nó không phải tham số của TEDS. Mặc định lấy
TABLE_STRUCT_SCORE_THRESH trong config/settings.py (0,5), giống main.py.

Thư mục output:
  01-04_*            OCR, dùng chung cho mọi ngưỡng (chạy lại sẽ bỏ qua file đã có)
  thresh_<t>/        structure TATR, predictions và reports TEDS của từng ngưỡng

Script giữ cố định cùng một kết quả TATR cho cả ba nhánh, sau đó chỉ thay OCR:
  1) Surya-only       : toàn bộ OCR từ Surya
  2) PaddleOCR-only   : toàn bộ text PaddleOCR (không lọc riêng chuỗi số)
  3) Hybrid           : Surya làm nền + Paddle thay/bổ sung chuỗi số (đúng merger)

Lưu ý: step2_paddle_numbers.py của project chỉ lọc chuỗi số. Vì thế không thể
coi output của step2 là một baseline PaddleOCR đầy đủ cho TEDS text. Script này
chạy PaddleOCR.predict trực tiếp để lấy toàn bộ rec_texts và rec_polys.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]   # project root (this file is in tools/)
sys.path.insert(0, str(ROOT))

# Đặt biến môi trường giống main.py trước khi khởi tạo Paddle trong worker.
os.environ.setdefault("FLAGS_call_stack_level", "0")

from steps import step1_surya_ocr, step2_paddle_numbers, step3_merger
from steps import step5_table_structure, step6_match

try:
    from config.settings import PADDLE_LANG as CFG_PADDLE_LANG
except Exception:
    CFG_PADDLE_LANG = "vi"

try:
    from config.settings import TABLE_STRUCT_MODEL_PATH as CFG_TABLE_MODEL
except Exception:
    CFG_TABLE_MODEL = ROOT / "models" / "model_39_VietFinTab.pth"

try:
    from config.settings import TABLE_STRUCT_SCORE_THRESH as CFG_SCORE_THRESH
except Exception:
    CFG_SCORE_THRESH = 0.5

try:
    from config.settings import TABLE_STRUCT_DEVICE as CFG_TABLE_DEVICE
except Exception:
    CFG_TABLE_DEVICE = "cpu"

try:
    from config.settings import GPU_DEVICE as CFG_GPU_DEVICE
    from config.settings import BATCH_SIZE as CFG_BATCH_SIZE
    from config.settings import USE_FLOAT16 as CFG_USE_FLOAT16
except Exception:
    CFG_GPU_DEVICE, CFG_BATCH_SIZE, CFG_USE_FLOAT16 = 0, 1, True


def _get_value(result: Any, key: str, default=None):
    try:
        return result.get(key, default)
    except Exception:
        try:
            return result[key]
        except Exception:
            return default


def _quad_to_xyxy(quad: Any) -> list[int] | None:
    """Paddle polygon (4 điểm) -> bbox [x1,y1,x2,y2]."""
    if hasattr(quad, "tolist"):
        quad = quad.tolist()
    try:
        xs = [float(point[0]) for point in quad]
        ys = [float(point[1]) for point in quad]
    except (TypeError, ValueError, IndexError):
        return None
    if not xs or not ys:
        return None
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1), round(y1), round(x2), round(y2)]


def _paddle_fulltext_worker(image_path: str, lang: str, result_path: str,
                            engine_kwargs: dict[str, Any]):
    """Chạy 1 ảnh trong process riêng để cô lập lỗi native của Paddle."""
    import cv2
    from paddleocr import PaddleOCR

    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError(f"Không đọc được ảnh: {image_path}")

    engine = PaddleOCR(lang=lang, **engine_kwargs)
    results = engine.predict(img)
    ocr_items: list[dict] = []

    for res in results or []:
        texts = _get_value(res, "rec_texts", None)
        if texts is None:
            texts = []
        elif hasattr(texts, "tolist"):
            texts = texts.tolist()
        polys = _get_value(res, "rec_polys", None)
        if polys is None:
            polys = _get_value(res, "dt_polys", None)
        if polys is None:
            continue

        for text, polygon in zip(texts, polys):
            text = str(text).strip()
            if not text:
                continue
            bbox = _quad_to_xyxy(polygon)
            if bbox is None:
                continue
            ocr_items.append({"text": text, "bbox": bbox})

    # Sắp xếp trên xuống dưới, trái sang phải để ổn định thứ tự đầu ra.
    ocr_items.sort(key=lambda item: (item["bbox"][1] // 20, item["bbox"][0]))
    Path(result_path).write_text(
        json.dumps({"ocr": ocr_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _run_paddle_fulltext(images: list[Path], out_dir: Path, lang: str,
                         timeout_sec: int, no_skip: bool) -> tuple[int, int]:
    """Trả về (số ảnh thành công, số ảnh lỗi/timeout)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(exist_ok=True)

    try:
        engine_kwargs = step2_paddle_numbers._engine_kwargs()
    except Exception:
        engine_kwargs = {}

    ctx = mp.get_context("spawn")
    ok = failed = 0
    for idx, image_path in enumerate(images, 1):
        out_path = out_dir / f"{image_path.stem}.json"
        if out_path.exists() and not no_skip:
            print(f"[Paddle full] SKIP {image_path.name} (đã có output)")
            ok += 1
            continue

        temp_path = tmp_dir / f"{image_path.stem}_{os.getpid()}_result.json"
        temp_path.unlink(missing_ok=True)
        print(f"[Paddle full] {idx}/{len(images)} {image_path.name}")
        proc = ctx.Process(
            target=_paddle_fulltext_worker,
            args=(str(image_path), lang, str(temp_path), engine_kwargs),
        )
        proc.start()
        proc.join(timeout=timeout_sec)

        if proc.is_alive():
            proc.terminate()
            proc.join()
            print(f"  ERROR: timeout sau {timeout_sec}s")
            failed += 1
            continue
        if proc.exitcode != 0 or not temp_path.exists():
            print(f"  ERROR: Paddle worker exitcode={proc.exitcode}")
            failed += 1
            continue

        temp_path.replace(out_path)
        data = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"  OK: {len(data.get('ocr', []))} vùng text")
        ok += 1

    # Dọn thư mục tạm nếu rỗng.
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return ok, failed


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _make_predictions(images: list[Path], structure_dir: Path,
                      ocr_dir: Path, pred_dir: Path,
                      no_skip: bool) -> tuple[int, int]:
    """Giữ chung TATR, chỉ thay nguồn OCR rồi match ra cells JSON."""
    pred_dir.mkdir(parents=True, exist_ok=True)
    ok = failed = 0
    for image_path in images:
        stem = image_path.stem
        structure_path = structure_dir / f"{stem}.json"
        ocr_path = ocr_dir / f"{stem}.json"
        pred_path = pred_dir / f"{stem}.json"

        if pred_path.exists() and not no_skip:
            ok += 1
            continue
        problem = False
        try:
            if not structure_path.exists():
                print(f"  CẢNH BÁO {stem}: thiếu structure; ghi prediction rỗng để không làm lệch mẫu đánh giá")
                structure_data = []
                problem = True
            else:
                structure_data = _load_json(structure_path)

            if not ocr_path.exists():
                print(f"  CẢNH BÁO {stem}: thiếu OCR; đánh giá với OCR rỗng (không bỏ mẫu khỏi TEDS)")
                ocr_items = []
                problem = True
            else:
                ocr_data = _load_json(ocr_path)
                ocr_items = [dict(it, text=step1_surya_ocr._strip_html(it.get("text", "")))
                         for it in ocr_data.get("ocr", [])]

            if not structure_data:
                # Giữ file prediction rỗng để TEDS evaluator ghi nhận mẫu này.
                cells = []
            else:
                cells = step6_match._build_cells(structure_data)
                cells, _outside = step6_match._match(
                    cells, ocr_items, offset_x=0, offset_y=0
                )
                for cell in cells:
                    cell.pop("_texts", None)
                    cell.pop("_items", None)

            pred_path.write_text(
                json.dumps({"cells": cells}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if problem:
                failed += 1
            else:
                ok += 1
        except Exception as exc:
            print(f"  ERROR {stem}: {type(exc).__name__}: {exc}; ghi prediction rỗng")
            pred_path.write_text(
                json.dumps({"cells": []}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            failed += 1
    return ok, failed   # ok + failed = number of images


def _run_evaluator(gt_dir: Path, pred_dir: Path, report_path: Path,
                   worst: int) -> int:
    evaluator = ROOT / "tools" / "teds_eval.py"
    if not evaluator.exists():
        print(f"Không tìm thấy {evaluator}. Hãy đặt teds_eval.py cạnh script này.")
        return 2
    cmd = [
        sys.executable, str(evaluator),
        "--pred", str(pred_dir),
        "--gt", str(gt_dir),
        "--worst", str(worst),
        "--out", str(report_path),
    ]
    print("\nChạy:", " ".join(f'"{p}"' if " " in p else p for p in cmd))
    return subprocess.run(cmd, cwd=ROOT).returncode


def main():
    parser = argparse.ArgumentParser(
        description="So sánh TEDS: Surya-only vs PaddleOCR-only vs Hybrid OCR"
    )
    parser.add_argument("--val-images", required=True, type=Path,
                        help="Thư mục ảnh validation crop sẵn, một bảng/ảnh")
    parser.add_argument("--gt", type=Path, default=None,
                        help="Thư mục ground-truth JSON; nếu có sẽ tự chạy teds_eval.py")
    parser.add_argument("--out", required=True, type=Path,
                        help="Thư mục lưu OCR, structure, predictions và reports")
    parser.add_argument("--table-model", type=Path, default=Path(CFG_TABLE_MODEL),
                        help="Đường dẫn checkpoint TATR VietFinTab")
    parser.add_argument("--table-device", default=str(CFG_TABLE_DEVICE),
                        help="cpu hoặc cuda")
    parser.add_argument("--score-thresh", type=float, nargs="+", default=[float(CFG_SCORE_THRESH)],
                        help="Ngưỡng tin cậy TATR, có thể nhiều giá trị (vd 0.3 0.5). "
                             f"Mặc định {CFG_SCORE_THRESH} từ config/settings.py")
    parser.add_argument("--paddle-lang", default=CFG_PADDLE_LANG)
    parser.add_argument("--surya-gpu", type=int, default=int(CFG_GPU_DEVICE))
    parser.add_argument("--surya-batch-size", type=int, default=int(CFG_BATCH_SIZE))
    parser.add_argument("--surya-float16", action=argparse.BooleanOptionalAction,
                        default=bool(CFG_USE_FLOAT16))
    parser.add_argument("--paddle-timeout", type=int, default=300)
    parser.add_argument("--worst", type=int, default=15)
    parser.add_argument("--no-skip", action="store_true",
                        help="Chạy lại và ghi đè kết quả đã tồn tại")
    args = parser.parse_args()

    val_dir = args.val_images.resolve()
    out_root = args.out.resolve()
    model_path = args.table_model.resolve()
    if not val_dir.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục ảnh validation: {val_dir}")
    if not model_path.exists():
        raise SystemExit(f"Không tìm thấy checkpoint TATR: {model_path}")

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    images = sorted(p for p in val_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in image_exts)
    if not images:
        raise SystemExit(f"Không tìm thấy ảnh trong: {val_dir}")
    print(f"Tổng số ảnh validation: {len(images)}")

    dirs = {
        "surya": out_root / "01_surya_ocr",
        "paddle_numbers": out_root / "02_paddle_numbers",
        "hybrid": out_root / "03_hybrid_ocr",
        "paddle_full": out_root / "04_paddle_fulltext_ocr",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    no_skip = args.no_skip

    print("\n[1/6] Chạy Surya OCR...")
    surya_stats = step1_surya_ocr.run(
        input_dir=val_dir,
        output_dir=dirs["surya"],
        gpu_device=args.surya_gpu,
        batch_size=args.surya_batch_size,
        use_float16=args.surya_float16,
        supported_exts=image_exts,
        skip_existing=not no_skip,
    )
    print("Surya:", surya_stats)

    print("\n[2/6] Chạy Paddle numbers cho nhánh Hybrid...")
    paddle_stats = step2_paddle_numbers.run(
        input_dir=val_dir,
        output_dir=dirs["paddle_numbers"],
        lang=args.paddle_lang,
        supported_exts=image_exts,
        skip_existing=not no_skip,
    )
    print("Paddle numbers:", paddle_stats)

    print("\n[3/6] Tạo OCR Hybrid theo merger hiện tại...")
    hybrid_stats = step3_merger.run(
        surya_dir=dirs["surya"],
        paddle_dir=dirs["paddle_numbers"],
        output_dir=dirs["hybrid"],
        skip_existing=not no_skip,
    )
    print("Hybrid:", hybrid_stats)

    print("\n[4/6] Chạy PaddleOCR full-text baseline (giữ cả chữ và số)...")
    p_ok, p_failed = _run_paddle_fulltext(
        images, dirs["paddle_full"], args.paddle_lang,
        args.paddle_timeout, no_skip
    )
    print(f"Paddle full-text: {p_ok} OK, {p_failed} lỗi")

    gt_dir = None
    if args.gt:
        gt_dir = args.gt.resolve()
        if not gt_dir.is_dir():
            raise SystemExit(f"Không tìm thấy ground-truth directory: {gt_dir}")

    summary = {
        "n_validation_images": len(images),
        "surya_stats": surya_stats,
        "paddle_numbers_stats": paddle_stats,
        "hybrid_stats": hybrid_stats,
        "paddle_fulltext_ok": p_ok,
        "paddle_fulltext_failed": p_failed,
        "by_threshold": {},
    }
    configs = [("surya", "Surya-only", dirs["surya"]),
               ("paddle", "PaddleOCR-only (full-text)", dirs["paddle_full"]),
               ("hybrid", "Hybrid", dirs["hybrid"])]

    for thresh in args.score_thresh:
        tdir = out_root / f"thresh_{thresh:g}"
        struct_dir = tdir / "05_structure"
        print(f"\n[5/6] TATR, ngưỡng {thresh:g} (một lần, dùng chung cho ba nhánh OCR)...")
        structure_stats = step5_table_structure.run(
            crops_dir=val_dir,
            output_dir=struct_dir,
            model_path=model_path,
            device=args.table_device,
            score_thresh=thresh,
            skip_existing=not no_skip,
        )
        print("TATR:", structure_stats)

        print(f"\n[6/6] Match từng nguồn OCR với structure ngưỡng {thresh:g}...")
        entry = {"structure_dir": str(struct_dir), "structure_stats": structure_stats,
                 "match": {}, "teds": {}}
        for label, name, ocr_dir in configs:
            pred_dir = tdir / f"pred_{label}"
            ok, failed = _make_predictions(images, struct_dir, ocr_dir, pred_dir, no_skip)
            print(f"  {name}: {ok} OK, {failed} lỗi/thiếu")
            entry["match"][label] = {"ok": ok, "failed": failed, "pred_dir": str(pred_dir)}
            if gt_dir:
                report_path = tdir / "reports" / f"teds_{label}.json"
                report_path.parent.mkdir(parents=True, exist_ok=True)
                rc = _run_evaluator(gt_dir, pred_dir, report_path, args.worst)
                if rc != 0:
                    print(f"CẢNH BÁO: teds_eval cho {label} trả mã {rc}")
                elif report_path.exists():
                    entry["teds"][label] = _load_json(report_path).get("summary", {})
        summary["by_threshold"][f"{thresh:g}"] = entry

    (out_root / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if gt_dir:
        print("\n=== TÓM TẮT TEDS ===")
        print(f"{'Ngưỡng':>7} {'Cấu hình':<10} {'TEDS-Struct':>11} {'TEDS':>7} {'Số ảnh':>7}")
        for t, entry in summary["by_threshold"].items():
            for label, _, _ in configs:
                r = entry["teds"].get(label)
                if r:
                    print(f"{t:>7} {label:<10} {r.get('avg_teds_struct', float('nan')):>11.4f} "
                          f"{r.get('avg_teds', float('nan')):>7.4f} {r.get('n_evaluated', 0):>7}")
    else:
        print("\nChưa có --gt nên chưa chấm TEDS. Chạy thủ công, ví dụ:")
        for t in summary["by_threshold"]:
            print(f'  py -3.10 tools/teds_eval.py --pred "{out_root / f"thresh_{t}" / "pred_hybrid"}" '
                  f'--gt validation\\validation\\labels')

    print(f"\nHoàn tất. Output tại: {out_root}")
    print("TEDS-Struct phải giống nhau giữa 3 nhánh của cùng một ngưỡng vì cấu trúc TATR là chung.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
