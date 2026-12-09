"""
evaluate_bbox.py - bounding-box quality of one OCR model against the 1,000-image OCR ground truth
(Table 3.2 of the report): mAP, precision, recall, mean IoU, Merge Error Rate.
The metric code below is the original evaluation script, unchanged; only the command-line arguments and the
output folder were added.

    python evaluation/ocr/evaluate_bbox.py --gt <gt_json_folder> --pred <model_json_folder> --model Surya

Input: one JSON per image in each folder, same file name, {"ocr": [{"text": "...", "bbox": [x1, y1, x2, y2]}, ...]}.
Run it with no arguments to be asked for the values interactively (original behaviour).

How to read the numbers:
- a predicted box is a true positive when its IoU with a not-yet-matched ground-truth box is >= --iou (greedy);
- "mAP" uses each box's best IoU as its score (OCR models give no box confidence) and 11-point interpolation,
  so every true positive ranks before every false positive and the value equals k/11, where k is the number of
  recall levels 0.0, 0.1, ..., 1.0 reached: it is a step function of recall, not an independent measure;
- Merge Error Rate = share of predicted boxes that overlap (IoU > 0.1) two or more ground-truth boxes.
"""
import argparse
import json
import os
from pathlib import Path


# ============================================================
#   CAC HAM TINH METRIC
# ============================================================

def compute_iou(boxA, boxB):
    """Tinh IoU giua 2 bbox [x1,y1,x2,y2]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def compute_ap(precisions, recalls):
    """
    Tinh Average Precision bang phuong phap 11-point interpolation.
    """
    ap = 0.0
    for t in [i / 10.0 for i in range(0, 11)]:
        prec_at_rec = [p for p, r in zip(precisions, recalls) if r >= t]
        ap += max(prec_at_rec) if prec_at_rec else 0.0
    return ap / 11.0


def is_merged_box(pred_box, gt_boxes, iou_threshold=0.1):
    """
    Kiem tra xem 1 bbox du doan co bi "merge" (chua nhieu bbox that) khong.
    Dieu kien: pred_box overlap voi >= 2 gt_box khac nhau.
    """
    overlapping = 0
    for gt_box in gt_boxes:
        if compute_iou(pred_box, gt_box) > iou_threshold:
            overlapping += 1
    return overlapping >= 2


def evaluate_single_image(gt_boxes, pred_boxes, iou_threshold=0.5):
    """
    Danh gia 1 anh:
    - Tinh TP, FP, FN de tinh Precision/Recall
    - Tinh IoU trung binh
    - Tinh Merge Error Rate
    - Tra ve cac gia tri de tinh AP
    """
    n_gt   = len(gt_boxes)
    n_pred = len(pred_boxes)

    if n_gt == 0 and n_pred == 0:
        return {"precision": 1.0, "recall": 1.0, "iou_mean": 1.0,
                "merge_error_rate": 0.0, "n_gt": 0, "n_pred": 0,
                "tp": 0, "fp": 0, "fn": 0, "n_merged": 0,
                "iou_scores": [], "matched_ious": []}

    if n_gt == 0:
        return {"precision": 0.0, "recall": 1.0, "iou_mean": 0.0,
                "merge_error_rate": 0.0, "n_gt": 0, "n_pred": n_pred,
                "tp": 0, "fp": n_pred, "fn": 0, "n_merged": 0,
                "iou_scores": [], "matched_ious": []}

    if n_pred == 0:
        return {"precision": 0.0, "recall": 0.0, "iou_mean": 0.0,
                "merge_error_rate": 0.0, "n_gt": n_gt, "n_pred": 0,
                "tp": 0, "fp": 0, "fn": n_gt, "n_merged": 0,
                "iou_scores": [], "matched_ious": []}

    # Tinh IoU matrix (pred x gt)
    iou_matrix = []
    for pred_box in pred_boxes:
        row = [compute_iou(pred_box, gt_box) for gt_box in gt_boxes]
        iou_matrix.append(row)

    # Matching tham lam: moi pred_box khop voi gt_box co IoU cao nhat
    matched_gt   = set()
    matched_ious = []
    tp = 0
    fp = 0

    # Sap xep pred theo IoU cao nhat de match tot hon
    pred_order = sorted(range(n_pred),
                        key=lambda i: max(iou_matrix[i]),
                        reverse=True)

    for pred_idx in pred_order:
        ious = iou_matrix[pred_idx]
        best_iou   = -1
        best_gt_idx = -1
        for gt_idx, iou in enumerate(ious):
            if gt_idx not in matched_gt and iou > best_iou:
                best_iou    = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_gt_idx)
            matched_ious.append(best_iou)
        else:
            fp += 1

    fn = n_gt - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    iou_mean  = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0

    # Merge Error Rate
    n_merged = sum(1 for pred_box in pred_boxes
                   if is_merged_box(pred_box, gt_boxes, iou_threshold=0.1))
    merge_error_rate = n_merged / n_pred if n_pred > 0 else 0.0

    # Tat ca IoU scores (dung de ve PR curve)
    all_ious = [max(row) for row in iou_matrix]

    return {
        "precision":        precision,
        "recall":           recall,
        "iou_mean":         iou_mean,
        "merge_error_rate": merge_error_rate,
        "n_gt":             n_gt,
        "n_pred":           n_pred,
        "tp":               tp,
        "fp":               fp,
        "fn":               fn,
        "n_merged":         n_merged,
        "iou_scores":       all_ious,
        "matched_ious":     matched_ious,
    }


def compute_map(all_results, iou_threshold=0.5):
    """
    Tinh mAP tren tat ca anh.
    Thu thap tat ca (score, tp/fp) -> sap xep -> tinh PR curve -> AP.
    Vi OCR khong co confidence score rieng, dung IoU lam proxy score.
    """
    detections = []  # (iou_score, is_tp)
    total_gt   = 0

    for res in all_results:
        total_gt += res["n_gt"]
        n_pred    = res["n_pred"]
        iou_scores = res["iou_scores"]

        for i, score in enumerate(iou_scores):
            is_tp = score >= iou_threshold
            detections.append((score, is_tp))

    if not detections or total_gt == 0:
        return 0.0

    # Sap xep theo score giam dan
    detections.sort(key=lambda x: x[0], reverse=True)

    precisions = []
    recalls    = []
    tp_cum = 0
    fp_cum = 0

    for score, is_tp in detections:
        if is_tp:
            tp_cum += 1
        else:
            fp_cum += 1
        prec = tp_cum / (tp_cum + fp_cum)
        rec  = tp_cum / total_gt
        precisions.append(prec)
        recalls.append(rec)

    return compute_ap(precisions, recalls)


# ============================================================
#   DOC FILE VA DANH GIA
# ============================================================

def load_boxes(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return [item['bbox'] for item in data.get('ocr', []) if 'bbox' in item]


def evaluate_all(gt_folder, pred_folder, iou_threshold=0.5):
    gt_folder   = Path(gt_folder)
    pred_folder = Path(pred_folder)

    gt_files = sorted(gt_folder.glob('*.json'))
    if not gt_files:
        print(f"Khong tim thay file JSON trong: {gt_folder}")
        return []

    results      = []
    missing      = []
    error_files  = []

    for gt_path in gt_files:
        pred_path = pred_folder / gt_path.name
        if not pred_path.exists():
            missing.append(gt_path.name)
            continue
        try:
            gt_boxes   = load_boxes(gt_path)
            pred_boxes = load_boxes(pred_path)
            res = evaluate_single_image(gt_boxes, pred_boxes, iou_threshold)
            res['filename'] = gt_path.name
            results.append(res)
            print(f"  OK  {gt_path.name:40s} | GT={res['n_gt']:3d} PRED={res['n_pred']:3d} "
                  f"P={res['precision']:.2f} R={res['recall']:.2f} IoU={res['iou_mean']:.2f}")
        except Exception as e:
            error_files.append((gt_path.name, str(e)))
            print(f"  LOI {gt_path.name}: {e}")

    if missing:
        print(f"\nThieu {len(missing)} file du doan (khong co trong pred folder)")
    if error_files:
        print(f"Loi khi xu ly {len(error_files)} file")

    return results


def print_summary(results, model_name, iou_threshold=0.5, out_dir="."):
    if not results:
        print("Khong co ket qua.")
        return

    n = len(results)

    # Tinh trung binh co trong so theo so luong bbox
    total_gt   = sum(r['n_gt']   for r in results)
    total_pred = sum(r['n_pred'] for r in results)
    total_tp   = sum(r['tp']     for r in results)
    total_fp   = sum(r['fp']     for r in results)
    total_fn   = sum(r['fn']     for r in results)
    total_merged = sum(r['n_merged'] for r in results)

    # Micro average (tinh tren tong the)
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    micro_recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    micro_iou       = sum(iou for r in results for iou in r['matched_ious'])
    micro_iou      /= total_tp if total_tp > 0 else 1
    merge_error_rate = total_merged / total_pred if total_pred > 0 else 0

    # mAP
    map_score = compute_map(results, iou_threshold)

    # Macro average (trung binh tren tung anh)
    macro_precision = sum(r['precision'] for r in results) / n
    macro_recall    = sum(r['recall']    for r in results) / n
    macro_iou       = sum(r['iou_mean']  for r in results) / n

    print("\n" + "=" * 60)
    print(f"  KET QUA DANH GIA BBOX: {model_name}")
    print("=" * 60)
    print(f"Tong so file      : {n}")
    print(f"Tong GT bbox      : {total_gt}")
    print(f"Tong PRED bbox    : {total_pred}")
    print(f"IoU threshold     : {iou_threshold}")
    print()
    print(f"mAP               : {map_score*100:.2f}%   (> 50% la tot)")
    print()
    print("MICRO AVERAGE (tinh tren tong the):")
    print(f"  Precision       : {micro_precision*100:.2f}%")
    print(f"  Recall          : {micro_recall*100:.2f}%   (> 95% la tot)")
    print(f"  IoU trung binh  : {micro_iou:.4f}          (> 0.85 la tot)")
    print(f"  Merge Error Rate: {merge_error_rate*100:.2f}%   (< 1% la tot)")
    print()
    print("MACRO AVERAGE (trung binh tung anh):")
    print(f"  Precision       : {macro_precision*100:.2f}%")
    print(f"  Recall          : {macro_recall*100:.2f}%")
    print(f"  IoU trung binh  : {macro_iou:.4f}")
    print()

    # Worst 3
    worst = sorted(results, key=lambda x: x['recall'])[:3]
    print("3 FILE RECALL THAP NHAT:")
    for i, r in enumerate(worst, 1):
        print(f"  {i}. {r['filename']}: Recall={r['recall']*100:.1f}% "
              f"IoU={r['iou_mean']:.2f} Merged={r['n_merged']}")

    # Luu ket qua
    os.makedirs(out_dir, exist_ok=True)
    output_file = os.path.join(out_dir, f"{model_name.lower().replace(' ', '_')}_bbox_evaluation.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'model':              model_name,
            'iou_threshold':      iou_threshold,
            'total_files':        n,
            'total_gt_boxes':     total_gt,
            'total_pred_boxes':   total_pred,
            'mAP_percent':        round(map_score * 100, 2),
            'micro_precision':    round(micro_precision * 100, 2),
            'micro_recall':       round(micro_recall * 100, 2),
            'micro_iou_mean':     round(micro_iou, 4),
            'merge_error_rate':   round(merge_error_rate * 100, 2),
            'macro_precision':    round(macro_precision * 100, 2),
            'macro_recall':       round(macro_recall * 100, 2),
            'macro_iou_mean':     round(macro_iou, 4),
            'details':            [{k: v for k, v in r.items()
                                    if k not in ('iou_scores', 'matched_ious')}
                                   for r in results]
        }, f, indent=2, ensure_ascii=False)

    print(f"\nDa luu ket qua: {output_file}")
    print("=" * 60)


# ============================================================
#   MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="OCR bounding-box evaluation (mAP, recall, IoU, Merge Error Rate)")
    ap.add_argument("--gt", help="ground-truth JSON folder")
    ap.add_argument("--pred", help="OCR result JSON folder (same file names as --gt)")
    ap.add_argument("--model", help="model name used in the output file name, e.g. Surya, PP-OCRv5")
    ap.add_argument("--iou", type=float, default=None, help="IoU threshold for a match (default 0.5)")
    ap.add_argument("--out", default=".", help="folder for <model>_bbox_evaluation.json (default: current folder)")
    args = ap.parse_args()

    print("=" * 60)
    print("  DANH GIA BBOX OCR - mAP / Recall / IoU / Merge Error Rate")
    print("=" * 60)

    gt_folder   = args.gt or input("Ground truth folder: ").strip().strip('"')
    pred_folder = args.pred or input("OCR result folder  : ").strip().strip('"')
    model_name  = args.model or input("Model name         : ").strip()

    if args.iou is not None:
        iou_threshold = args.iou
    elif args.gt and args.pred and args.model:
        iou_threshold = 0.5
    else:
        iou_str = input("IoU threshold (Enter = 0.5): ").strip()
        iou_threshold = float(iou_str) if iou_str else 0.5

    if not os.path.exists(gt_folder):
        print(f"Khong tim thay folder: {gt_folder}")
        return
    if not os.path.exists(pred_folder):
        print(f"Khong tim thay folder: {pred_folder}")
        return

    print(f"\nGround truth : {gt_folder}")
    print(f"OCR results  : {pred_folder}")
    print(f"Model        : {model_name}")
    print(f"IoU threshold: {iou_threshold}")
    print("\nDang xu ly...\n")

    results = evaluate_all(gt_folder, pred_folder, iou_threshold)
    print_summary(results, model_name, iou_threshold, args.out)


if __name__ == "__main__":
    main()
