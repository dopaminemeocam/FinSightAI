"""
evaluate_ocr.py - CER / WER / Number Accuracy of one OCR model against the 1,000-image OCR ground truth
(Table 3.1 of the report). The metric code below is the original evaluation script, unchanged; only the
command-line arguments and the output folder were added.

    python evaluation/ocr/evaluate_ocr.py --gt <gt_json_folder> --pred <model_json_folder> --model Surya

Input: one JSON per image in each folder, same file name, {"ocr": [{"text": "...", "bbox": [x1, y1, x2, y2]}, ...]}.
Run it with no arguments to be asked for the three values interactively (original behaviour).
Output: <out>/<model>_evaluation.json + a summary printed on screen.

    pip install Levenshtein
"""
import argparse
import json
import os
from pathlib import Path
import Levenshtein
import re

def calculate_cer(gt_text, pred_text):
    if not gt_text:
        return 0 if not pred_text else 1
    distance = Levenshtein.distance(gt_text.strip(), pred_text.strip())
    return distance / len(gt_text)

def calculate_wer(gt_text, pred_text):
    gt_words = gt_text.strip().split()
    pred_words = pred_text.strip().split()
    if not gt_words:
        return 0 if not pred_words else 1
    distance = Levenshtein.distance(gt_words, pred_words)
    return distance / len(gt_words)

def extract_numbers(text):
    numbers = re.findall(r'-?[\d,]+\.?\d*', text)
    numbers = [n.replace('.', '') for n in numbers]
    return numbers

def extract_text_only(text):
    text_only = re.sub(r'[\d,\.]+', '', text)
    text_only = re.sub(r'\s+', ' ', text_only).strip()
    return text_only

def sort_by_bbox(boxes, y_threshold=10):
    """
    Sort text boxes by position: top to bottom, left to right
    """
    if not boxes:
        return boxes
    
    sorted_by_y = sorted(boxes, key=lambda x: x['bbox'][1])
    
    lines = []
    current_line = [sorted_by_y[0]]
    current_y = sorted_by_y[0]['bbox'][1]
    
    for box in sorted_by_y[1:]:
        y = box['bbox'][1]
        if abs(y - current_y) <= y_threshold:
            current_line.append(box)
        else:
            lines.append(sorted(current_line, key=lambda x: x['bbox'][0]))
            current_line = [box]
            current_y = y
    
    lines.append(sorted(current_line, key=lambda x: x['bbox'][0]))
    
    result = []
    for line in lines:
        result.extend(line)
    
    return result

def evaluate_ocr_file(gt_filepath, pred_filepath):
    with open(gt_filepath, 'r', encoding='utf-8') as f:
        gt_data = json.load(f)
    with open(pred_filepath, 'r', encoding='utf-8') as f:
        pred_data = json.load(f)
    
    gt_boxes = sort_by_bbox(gt_data['ocr'])
    pred_boxes = sort_by_bbox(pred_data['ocr'])
    
    gt_texts = [item['text'] for item in gt_boxes]
    pred_texts = [item['text'] for item in pred_boxes]
    
    gt_full = ' '.join(gt_texts)
    pred_full = ' '.join(pred_texts)
    
    overall_cer = calculate_cer(gt_full, pred_full)
    overall_wer = calculate_wer(gt_full, pred_full)
    
    gt_numbers = extract_numbers(gt_full)
    pred_numbers = extract_numbers(pred_full)
    
    num_correct = 0
    for i, gt_num in enumerate(gt_numbers):
        if i < len(pred_numbers) and gt_num == pred_numbers[i]:
            num_correct += 1
    num_accuracy = num_correct / len(gt_numbers) if gt_numbers else 1.0
    
    gt_text_only = extract_text_only(gt_full)
    pred_text_only = extract_text_only(pred_full)
    
    text_cer = calculate_cer(gt_text_only, pred_text_only)
    text_wer = calculate_wer(gt_text_only, pred_text_only)
    
    return {
        'filename': os.path.basename(gt_filepath),
        'overall_cer': overall_cer,
        'overall_wer': overall_wer,
        'num_accuracy': num_accuracy,
        'num_count': len(gt_numbers),
        'text_cer': text_cer,
        'text_wer': text_wer
    }

def evaluate_all(gt_folder, pred_folder):
    results = []
    gt_files = list(Path(gt_folder).glob('*.json'))
    
    if not gt_files:
        print(f"Error: No JSON files found in {gt_folder}")
        return results
    
    for gt_path in gt_files:
        pred_path = Path(pred_folder) / gt_path.name
        if pred_path.exists():
            try:
                result = evaluate_ocr_file(gt_path, pred_path)
                results.append(result)
                print(f"Processed: {gt_path.name}")
            except Exception as e:
                print(f"Error {gt_path.name}: {e}")
        else:
            print(f"Missing: {gt_path.name}")
    
    return results

def print_summary(results, model_name, out_dir="."):
    if not results:
        print("No results to display")
        return
    
    n = len(results)
    
    avg_overall_cer = sum(r['overall_cer'] for r in results) / n
    avg_overall_wer = sum(r['overall_wer'] for r in results) / n
    avg_num_accuracy = sum(r['num_accuracy'] for r in results) / n
    avg_text_cer = sum(r['text_cer'] for r in results) / n
    avg_text_wer = sum(r['text_wer'] for r in results) / n
    
    total_num_values = sum(r['num_count'] for r in results)
    
    print("\n" + "="*60)
    print(f"RESULTS FOR: {model_name}")
    print("="*60)
    print(f"Total files: {n}")
    print()
    print("OVERALL (text + numbers):")
    print(f"  - CER: {avg_overall_cer*100:.2f}%")
    print(f"  - WER: {avg_overall_wer*100:.2f}%")
    print()
    print("NUMBER ONLY:")
    print(f"  - Accuracy: {avg_num_accuracy*100:.2f}%")
    print(f"  - Total number values: {total_num_values}")
    print()
    print("TEXT ONLY (numbers removed):")
    print(f"  - CER: {avg_text_cer*100:.2f}%")
    print(f"  - WER: {avg_text_wer*100:.2f}%")
    
    os.makedirs(out_dir, exist_ok=True)
    output_file = os.path.join(out_dir, f"{model_name.lower()}_evaluation.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'model': model_name,
            'total_files': n,
            'overall_cer_percent': round(avg_overall_cer * 100, 2),
            'overall_wer_percent': round(avg_overall_wer * 100, 2),
            'num_accuracy_percent': round(avg_num_accuracy * 100, 2),
            'text_cer_percent': round(avg_text_cer * 100, 2),
            'text_wer_percent': round(avg_text_wer * 100, 2),
            'details': results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved to: {output_file}")
    
    print("\n" + "="*60)
    print("WORST 3 FILES (highest CER):")
    print("="*60)
    worst_files = sorted(results, key=lambda x: x['overall_cer'], reverse=True)[:3]
    for i, f in enumerate(worst_files, 1):
        print(f"{i}. {f['filename']}: CER={f['overall_cer']*100:.2f}%")

def main():
    ap = argparse.ArgumentParser(description="OCR evaluation (CER, WER, Number Accuracy)")
    ap.add_argument("--gt", help="ground-truth JSON folder")
    ap.add_argument("--pred", help="OCR result JSON folder (same file names as --gt)")
    ap.add_argument("--model", help="model name used in the report and the output file name, e.g. Surya, PP-OCRv5")
    ap.add_argument("--out", default=".", help="folder for <model>_evaluation.json (default: current folder)")
    args = ap.parse_args()

    print("="*60)
    print("OCR EVALUATION TOOL (WITH BOUNDING BOX SORTING)")
    print("="*60)

    gt_folder = args.gt or input("Enter ground truth folder path: ").strip().strip('"')
    pred_folder = args.pred or input("Enter OCR result folder path: ").strip().strip('"')
    model_name = args.model or input("Enter model name (e.g., Pytesseract, PaddleOCR): ").strip()

    if not os.path.exists(gt_folder):
        print(f"Error: Ground truth folder not found: {gt_folder}")
        return

    if not os.path.exists(pred_folder):
        print(f"Error: OCR result folder not found: {pred_folder}")
        return

    print(f"\nGround truth: {gt_folder}")
    print(f"OCR results: {pred_folder}")
    print(f"Model: {model_name}")
    print("\nProcessing...")

    results = evaluate_all(gt_folder, pred_folder)
    print_summary(results, model_name, args.out)

if __name__ == "__main__":
    main()