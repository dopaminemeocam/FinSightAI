# Result files behind the numbers in the report

Raw outputs of the runs whose numbers are quoted in the report, kept so the tables can be checked.

| File | Produced by | Report table |
|---|---|---|
| `tesseract_evaluation.json`, `easyocr_evaluation.json`, `vietocr_evaluation.json` | `evaluation/ocr/evaluate_ocr.py` on `evaluation/predictions/` against `validation/validation/ocr` | 3.1, rows Tesseract, EasyOCR, VietOCR |
| `surya_bbox_evaluation.json` | `evaluation/ocr/evaluate_bbox.py` (Surya, 1,000 images, IoU 0.5) | 3.2, Surya row |
| `ppocrv5_bbox_evaluation.json` | same (PP-OCRv5) | 3.2, PP-OCRv5 row |
| `vietocr_bbox_evaluation.json` | same (VietOCR) | 3.2, VietOCR row |
| `teds_hybrid.json` | `tools/run_pipeline_on_validation.py` + `tools/teds_eval.py` (1,000 validation tables, default Hybrid OCR) | 3.6, 3.7 |
| `teds_surya_only.json`, `teds_ppocrv5_only.json` | same, with only Surya / only PP-OCRv5 as the OCR source | 3.6 |
| `step8_llm_report.md` | `steps/step8_postprocess.py` (6 pages, 17 tables) | 3.8 |

The three `teds_*.json` files come from the pipeline before the step 3 / step 6 changes described in
`REPRODUCE.md`, section 4; they are kept as the record of the reported run. Before the change described there, step 5
defaulted to a TATR confidence threshold of 0.3 when the caller passed none (see `REPRODUCE.md`, section 4).

Table 3.5 uses the **micro** averages of `evaluate_bbox.py` (computed over all boxes):
`micro_precision`, `micro_recall`, `micro_iou_mean`, `merge_error_rate`.
The `mAP_percent` field is not used: with no per-box confidence it is a step function of recall
(see `REPRODUCE.md`, section 1).
