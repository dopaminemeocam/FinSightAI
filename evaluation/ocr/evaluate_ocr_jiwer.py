"""
evaluate_ocr_jiwer.py - later version of evaluate_ocr.py: the same metrics (CER, WER, Number Accuracy, CER/WER
without digits) computed with the jiwer package, plus a list of the worst files and an optional character
alignment view. The metric code is the team's script, unchanged; only command-line arguments were added.

Results are identical to evaluate_ocr.py except for an image whose ground truth has no text: evaluate_ocr.py
then counts CER = 1, jiwer counts every inserted character (CER can exceed 1).

    python evaluation/ocr/evaluate_ocr_jiwer.py --gt <gt_json_folder> --pred <model_json_folder> --model Surya [--show-alignment]

    pip install jiwer
"""
import argparse
import json
import os
from pathlib import Path
import re
import jiwer

def extract_numbers(text):
    numbers = re.findall(r'-?[\d,]+\.?\d*', text)
    numbers = [n.replace('.', '') for n in numbers]
    return numbers

def extract_text_only(text):
    text_only = re.sub(r'[\d,\.]+', '', text)
    text_only = re.sub(r'\s+', ' ', text_only).strip()
    return text_only

def sort_by_bbox(boxes, y_threshold=10):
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
    
    # Core metrics
    cer = jiwer.cer(gt_full, pred_full)
    wer = jiwer.wer(gt_full, pred_full)
    
    # Number metrics
    gt_numbers = extract_numbers(gt_full)
    pred_numbers = extract_numbers(pred_full)
    
    num_correct = 0
    for i, gt_num in enumerate(gt_numbers):
        if i < len(pred_numbers) and gt_num == pred_numbers[i]:
            num_correct += 1
    num_accuracy = num_correct / len(gt_numbers) if gt_numbers else 1.0
    
    # Text only (numbers removed)
    gt_text_only = extract_text_only(gt_full)
    pred_text_only = extract_text_only(pred_full)
    
    text_cer = jiwer.cer(gt_text_only, pred_text_only)
    text_wer = jiwer.wer(gt_text_only, pred_text_only)
    
    return {
        'filename': os.path.basename(gt_filepath),
        'cer': cer,
        'wer': wer,
        'num_accuracy': num_accuracy,
        'num_count': len(gt_numbers),
        'text_cer': text_cer,
        'text_wer': text_wer,
        'gt_full': gt_full,
        'pred_full': pred_full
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
                print(f"  {gt_path.name}: CER={result['cer']*100:.2f}%")
            except Exception as e:
                print(f"  Error {gt_path.name}: {e}")
        else:
            print(f"  Missing: {gt_path.name}")
    
    return results

def print_summary(results, model_name, out_dir="."):
    if not results:
        print("No results to display")
        return
    
    n = len(results)
    
    avg_cer = sum(r['cer'] for r in results) / n
    avg_wer = sum(r['wer'] for r in results) / n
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
    print(f"  - CER: {avg_cer*100:.2f}%  (lower is better, target <5%)")
    print(f"  - WER: {avg_wer*100:.2f}%  (lower is better, target <10%)")
    print()
    print("NUMBER ONLY (MOST IMPORTANT):")
    print(f"  - Accuracy: {avg_num_accuracy*100:.2f}%  (higher is better, target >95%)")
    print(f"  - Total numbers: {total_num_values}")
    print()
    print("TEXT ONLY (numbers removed):")
    print(f"  - CER: {avg_text_cer*100:.2f}%")
    print(f"  - WER: {avg_text_wer*100:.2f}%")
    
    # Save results
    os.makedirs(out_dir, exist_ok=True)
    output_file = os.path.join(out_dir, f"{model_name.lower()}_evaluation.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'model': model_name,
            'total_files': n,
            'cer_percent': round(avg_cer * 100, 2),
            'wer_percent': round(avg_wer * 100, 2),
            'num_accuracy_percent': round(avg_num_accuracy * 100, 2),
            'text_cer_percent': round(avg_text_cer * 100, 2),
            'text_wer_percent': round(avg_text_wer * 100, 2),
            'details': [{k: v for k, v in r.items() if k not in ['gt_full', 'pred_full']} for r in results]
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved to: {output_file}")
    
    # Show worst files
    print("\n" + "="*60)
    print("WORST 5 FILES (highest CER):")
    print("="*60)
    worst_files = sorted(results, key=lambda x: x['cer'], reverse=True)[:5]
    for i, f in enumerate(worst_files, 1):
        print(f"  {i}. {f['filename']}: CER={f['cer']*100:.2f}%, Num Acc={f['num_accuracy']*100:.2f}%")
    
    # Show worst files by numerical accuracy
    print("\n" + "="*60)
    print("WORST 5 FILES FOR NUMBERS (lowest Numerical Accuracy):")
    print("="*60)
    worst_num_files = sorted(results, key=lambda x: x['num_accuracy'])[:5]
    for i, f in enumerate(worst_num_files, 1):
        print(f"  {i}. {f['filename']}: Num Acc={f['num_accuracy']*100:.2f}%")

def visualize_sample(results, model_name, num_samples=3):
    """Visualize alignment for sample files"""
    print("\n" + "="*60)
    print(f"VISUALIZATION (showing differences for {model_name})")
    print("="*60)
    
    # Take 3 worst files
    samples = sorted(results, key=lambda x: x['cer'], reverse=True)[:num_samples]
    
    for i, sample in enumerate(samples, 1):
        print(f"\n--- SAMPLE {i}: {sample['filename']} ---")
        print(f"CER: {sample['cer']*100:.2f}%")
        print("-" * 40)
        
        # Show alignment visualization
        alignment = jiwer.visualize_alignment(
            sample['gt_full'],
            sample['pred_full'],
            weight_equal=0,      # Don't show correct matches
            weight_substitute=1,  # Show substitutions
            weight_delete=1,      # Show deletions
            weight_insert=1       # Show insertions
        )
        print(alignment)
        print("-" * 40)

def main():
    ap = argparse.ArgumentParser(description="OCR evaluation with jiwer (CER, WER, Number Accuracy)")
    ap.add_argument("--gt", help="ground-truth JSON folder")
    ap.add_argument("--pred", help="OCR result JSON folder (same file names as --gt)")
    ap.add_argument("--model", help="model name used in the output file name")
    ap.add_argument("--out", default=".", help="folder for <model>_evaluation.json (default: current folder)")
    ap.add_argument("--show-alignment", action="store_true", help="print the alignment of the 3 worst files")
    args = ap.parse_args()
    interactive = not (args.gt and args.pred and args.model)

    print("="*60)
    print("OCR EVALUATION TOOL")
    print("Metrics: CER, WER, Numerical Accuracy, Text CER")
    print("="*60)

    gt_folder = args.gt or input("\nEnter ground truth folder path: ").strip().strip('"')
    pred_folder = args.pred or input("Enter OCR result folder path: ").strip().strip('"')
    model_name = args.model or input("Enter model name: ").strip()

    if not os.path.exists(gt_folder):
        print(f"Error: Ground truth folder not found: {gt_folder}")
        return

    if not os.path.exists(pred_folder):
        print(f"Error: OCR result folder not found: {pred_folder}")
        return

    print(f"\nGround truth: {gt_folder}")
    print(f"OCR results: {pred_folder}")
    print(f"Model: {model_name}")
    print("\nProcessing...\n")

    results = evaluate_all(gt_folder, pred_folder)
    print_summary(results, model_name, args.out)

    if interactive:
        show_viz = input("\nShow alignment visualization for worst files? (y/n): ").strip().lower() == 'y'
    else:
        show_viz = args.show_alignment
    if show_viz and results:
        visualize_sample(results, model_name, num_samples=3)

if __name__ == "__main__":
    main()