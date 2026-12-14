# Result files behind the numbers in the report

Raw outputs of the runs whose numbers are quoted in the report, kept so the tables can be checked.

| File | Produced by | Report table |
|---|---|---|
| `tesseract_evaluation.json`, `easyocr_evaluation.json`, `vietocr_evaluation.json` | `evaluation/ocr/evaluate_ocr.py` on `evaluation/predictions/` against `validation/validation/ocr` | 3.3, rows Tesseract, EasyOCR, VietOCR |
| `surya_bbox_evaluation.json` | `evaluation/ocr/evaluate_bbox.py` (Surya, 1,000 images, IoU 0.5) | 3.5, Surya row |
| `ppocrv5_bbox_evaluation.json` | same (PP-OCRv5) | 3.5, PP-OCRv5 row |
| `vietocr_bbox_evaluation.json` | same (VietOCR) | 3.5, VietOCR row |
| `teds_hybrid.json` | `tools/run_teds_ocr_comparison.py` (1,000 validation tables, TATR threshold 0.5, default Hybrid OCR) | 3.6-3.9 |
| `teds_surya_only.json`, `teds_ppocrv5_only.json` | same run, with only Surya / only PP-OCRv5 as the OCR source | 3.6, 3.8 |
| `step8_llm_report.md` | `steps/step8_postprocess.py` (6 pages, 17 tables) | 3.10 |

The three `teds_*.json` files were produced with the code in this repository.

Table 3.5 uses the **micro** averages of `evaluate_bbox.py` (computed over all boxes):
`micro_precision`, `micro_recall`, `micro_iou_mean`, `merge_error_rate`.
The `mAP_percent` field is not used: with no per-box confidence it is a step function of recall
(see `REPRODUCE.md`, section 1).
