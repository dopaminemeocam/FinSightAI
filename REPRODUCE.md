# Reproducing the results of the report

This file lists, for every result table in the FinSightAI report, the data and model files it needs and the
command that produces it. Commands are written for Windows (`py -3.10`); on Linux/macOS use `python3.10` and `/`.

Status legend: **ready** = everything needed is in this repository (plus the data files listed);
**partial** = a step is not in the repository yet (see "Missing" at the end).

| Report table | What | Status | Section |
|---|---|---|---|
| 3.3 | OCR quality: CER, WER, Number Accuracy (6 OCR models, 1,000 images) | partial | [1](#1-ocr-comparison-tables-33-35) |
| 3.5 | OCR bounding boxes (precision, recall, IoU, Merge Error Rate) | ready | [1](#1-ocr-comparison-tables-33-35) |
| 3.4 | OCR inference time | ready | [1](#1-ocr-comparison-tables-33-35) |
| 2.4, 3.1, 3.2 | YOLOv10n training and detection results | partial (page images not included) | [2](#2-yolov10n-table-detection-tables-24-31-32) |
| 2.5 | Table Transformer (TATR) structure model | not included | [3](#3-tatr-model-table-25) |
| 3.6-3.9 | Table structure + content vs ground truth (TEDS-Struct, TEDS) | partial (images and structure labels not included) | [4](#4-table-structure-and-content-teds-tables-36-39) |
| 3.10 | LLM text correction: baseline vs 3 LLM configurations | ready | [5](#5-llm-text-correction-table-310) |
| 3.11, demo | Example output and web demo | ready | [6](#6-full-pipeline-and-web-demo) |

## 0. Environment

```bash
py -3.10 -m venv .venv
.venv\Scripts\activate
py -3.10 -m pip install --no-deps -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

`requirements-lock.txt` is the exact environment (`pip freeze`) of the machine that ran the full pipeline (steps 1-9,
TEDS tables and the web demo).
`requirements.txt` lists only the direct dependencies with the same versions; use it on a machine where the lock file
cannot be installed as is (e.g. no CUDA 12.8), followed by `py -3.10 -m pip install table-transformer==1.0.6 --no-deps`.

Main library versions of the pipeline (from `requirements-lock.txt`):

| Component | Version |
|---|---|
| Python (pipeline) | 3.10 |
| surya-ocr / transformers / torch | 0.17.1 / 4.56.1 / 2.7.0 + CUDA 12.8 |
| paddlepaddle / paddleocr / paddlex | 3.0.0 / 3.4.1 / 3.4.3 |
| ultralytics (inference) | 8.4.32 |
| table-transformer | 1.0.6 |
| easyocr / vietocr | 1.7.2 / 0.3.13 |
| YOLO training (Colab) | Python 3.12, PyTorch 2.10 + CUDA 12.8, Ultralytics 8.1.34 (THU-MIG/yolov10 fork), Tesla T4 |

The OCR model comparison (Tables 3.3-3.5) was run by three team members on their own machines, each running some of
the models; the outputs were then scored with the same scripts and the same ground truth. Inference times in Table 3.4
therefore come from different machines. To run the comparison on one machine, install the extra packages in
`requirements-eval.txt` (OCR engines used only by `evaluation/ocr/run_models/` and the scoring scripts) on top of the
pipeline environment. The Tesseract engine itself is a separate program, not a pip package.

### Data and model files

Large files are **not** stored in this repository. `tools/data_sources.json` lists them, where they go and their
SHA-256; `tools/download_data.py` fetches the ones that have a URL and checks them.

```bash
py -3.10 tools/download_data.py --list          # what is needed, what is present, checksums OK?
py -3.10 tools/download_data.py --all           # download every entry that has a URL
py -3.10 tools/download_data.py yolo_weights    # or one entry by name
```

| File / folder | Used for | Where |
|---|---|---|
| `models/best_model.pt` (YOLOv10n, ~5.7 MB) | step 4 | `data_sources.json` entry `yolo_weights` |
| `data/yolo_labels/` (YOLO labels of 3,595 pages: 0 = company, 1 = report, 2 = table) | YOLO training (section 2) | in this repository |
| `data/ocr_labels/` (OCR ground truth of the 1,000 evaluation images: text + bbox per line) | Tables 3.3, 3.5 | in this repository |

Both datasets are released under CC BY 4.0 (`data/LICENSE.md`).
| `models/model_39_VietFinTab.pth` (Table Transformer structure checkpoint) | step 5 | not included (section 3) |

For maintainers, when publishing a file:
1. upload it (Hugging Face / Zenodo for data and weights, never into this git repository);
2. put the download URL in `data_sources.json` (`https://...`, or `hf://<model|dataset>/<owner>/<repo>/<file>`);
3. fill `sha256` with `py -3.10 tools/download_data.py --hash <entry>` run on the uploaded file, and set `license`;
4. never write access tokens or private share links into `data_sources.json`: the file is public.

## 1. OCR comparison (Tables 3.3-3.5)

`evaluation/ocr/evaluate_ocr.py` computes, for one OCR model, the averages over all images of:
overall CER / WER (text + numbers), Number Accuracy, and CER / WER with the digits removed.

Inputs: two folders with one JSON per image and the same file names,
`{"ocr": [{"text": "...", "bbox": [x1, y1, x2, y2]}, ...]}` - the ground truth (`data/ocr_labels/`) and the
model's output. The 1,000 table images themselves are not included in this repository.

The model outputs are produced with the scripts in `evaluation/ocr/run_models/` (one per model; the install
command of each engine is at the top of its script):

```bash
py -3.10 evaluation/ocr/run_models/surya_recognize.py         --input <images> --output results/pred/surya
py -3.10 evaluation/ocr/run_models/paddleocr_recognize_gpu.py --input <images> --output results/pred/ppocrv5
py -3.10 evaluation/ocr/run_models/vietocr_recognize.py       --input <images> --output results/pred/vietocr
py -3.10 evaluation/ocr/run_models/tesseract_recognize.py     --input <images> --output results/pred/tesseract
py -3.10 evaluation/ocr/run_models/easyocr_recognize.py       --input <images> --output results/pred/easyocr
py -3.10 evaluation/ocr/run_models/paddleocr_vl_recognize.py  --input <images> --output results/pred/paddleocr_vl
```

`paddleocr_recognize.py` is the same as `paddleocr_recognize_gpu.py` with PaddleOCR's default models and device;
`paddleocr_recognize_gpu.py` uses the `PP-OCRv5_server_rec` recognition model on GPU. VietOCR only recognises
cropped lines, so its script first finds text lines with OpenCV (adaptive threshold + horizontal dilation +
contours). Every script except `paddleocr_recognize.py` prints the average / total / fastest / slowest time per image
(Table 3.4). The VietOCR script needs `pip install vietocr`, which is not in
`requirements.txt`.

The outputs used for the report are in `evaluation/predictions/` (Tesseract, EasyOCR, VietOCR). To check a
script against them, run it on some of the 1,000 images and score it against the saved output:

```bash
py -3.10 evaluation/ocr/evaluate_ocr.py --gt evaluation/predictions/easyocr --pred results/pred/easyocr --model easyocr_check
```

Then score every model against the ground truth:

```bash
py -3.10 -m pip install Levenshtein
py -3.10 evaluation/ocr/evaluate_ocr.py --gt data/ocr_labels --pred results/pred/surya   --model Surya    --out results/ocr
py -3.10 evaluation/ocr/evaluate_ocr.py --gt data/ocr_labels --pred results/pred/ppocrv5 --model PP-OCRv5 --out results/ocr
# ... the same for Tesseract, EasyOCR, PaddleOCR-VL, VietOCR
```

Each run writes `results/ocr/<model>_evaluation.json` (averages + per-image details).

`evaluate_ocr_jiwer.py` is a later version of the same script that uses the `jiwer` package and can print the
alignment of the worst files (`--show-alignment`). Both give the same values, except for an image whose ground
truth has no text (`evaluate_ocr.py` counts CER = 1 there, jiwer counts every inserted character).
The outputs of Tesseract, EasyOCR and VietOCR are in `evaluation/predictions/`.

How the metrics are computed (needed to read Table 3.3 correctly):
- boxes are sorted top-to-bottom, left-to-right (lines grouped within 10 px), their texts are joined with spaces,
  and CER/WER are computed on the joined page text, then averaged over pages;
- Number Accuracy compares the n-th number of the ground truth with the n-th number of the prediction
  (thousand-separator dots removed), so one missed or extra number shifts every following comparison.

Table 3.5 uses the same two folders:

```bash
py -3.10 evaluation/ocr/evaluate_bbox.py --gt data/ocr_labels --pred results/pred/surya --model Surya --out results/ocr
```

It writes `results/ocr/<model>_bbox_evaluation.json` with micro averages (over all boxes) and macro averages
(over images) of precision, recall and mean IoU, plus mAP and Merge Error Rate. Table 3.5 reports the **micro**
averages (`micro_precision`, `micro_recall`, `micro_iou_mean`, `merge_error_rate`); the file of the reported Surya
run is `evaluation/reported_results/surya_bbox_evaluation.json`. Notes:
- a predicted box is a true positive when its IoU with a not-yet-matched ground-truth box is >= 0.5 (greedy);
- OCR models give no confidence per box, so "mAP" ranks boxes by their own best IoU and uses 11-point
  interpolation; all true positives then come before all false positives and the value is k/11, where k is the
  number of recall levels 0.0, 0.1, ..., 1.0 reached (recall 98% -> 90.91%, recall 54% -> 54.55%). It is a step
  function of recall, not a separate measure of quality, so the report shows precision instead;
- Merge Error Rate = share of predicted boxes that overlap (IoU > 0.1) two or more ground-truth boxes.

## 2. YOLOv10n table detection (Tables 2.4, 3.1, 3.2)

The labels are in `data/yolo_labels/` (one `.txt` per page, YOLO format); the page images are not included in this
repository. Build `ALL.zip` (`ALL/images/` + `ALL/label/`) and put it in Google Drive as described in
`training/yolo/README.md`. Then run `training/yolo/YOLOv10_training.ipynb` on Google
Colab (GPU runtime). The notebook:
1. copies `ALL.zip` from Google Drive and unzips it;
2. splits the 3,595 images 80/10/10 into train/val/test with `random.seed(42)`;
3. keeps only classes 0, 1, 2 (`company`, `report`, `table`);
4. installs the YOLOv10 fork (`pip install git+https://github.com/THU-MIG/yolov10.git`) and the `yolov10n.pt` weights;
5. trains 50 epochs, batch 16, image size 640 (cell "train");
6. evaluates on the validation set (Table 3.1, first row) and on the test set (Table 3.1 second row, Table 3.2).

The resulting `best_model.pt` is the file used by step 4 (`models/best_model.pt`). The notebook keeps the
outputs of the run reported in the paper (training log, metrics, plots).

## 3. TATR model (Table 2.5)

Step 5 uses a Table Transformer (TATR) structure checkpoint at `models/model_39_VietFinTab.pth` (or the path set in
`TABLE_STRUCT_MODEL_PATH`). It is not included in this repository; any Table Transformer structure checkpoint
loadable by the `table-transformer` package can be used.

## 4. Table structure and content (TEDS, Tables 3.6-3.9)

The validation images are already cropped to one table each, so step 4 (YOLO) is skipped.

```bash
# 0) data: table images in validation\validation\images, structure labels in validation\validation\labels
#    (not included in this repository)
# 1) run OCR + structure + matching on the validation crops
#    --score-thresh 0.3 = TATR threshold of the reported runs (the pipeline itself uses 0.5)
py -3.10 tools/run_pipeline_on_validation.py --val-images validation\validation\images --out validation_predictions --score-thresh 0.3
# 2) compare with the ground-truth structure labels
py -3.10 tools/teds_eval.py --pred validation_predictions --gt validation\validation\labels --out teds_report.json --worst 15
# Surya-only configuration (Table 3.8), reusing the Surya OCR of step 1)
py -3.10 tools/run_pipeline_on_validation.py --val-images validation\validation\images --out pred_surya --ocr surya --score-thresh 0.3 ^
    --surya-ocr-dir validation_predictions\_ocr
py -3.10 tools/teds_eval.py --pred pred_surya --gt validation\validation\labels --out teds_surya.json
```

`teds_report.json` contains `avg_teds_struct`, `avg_teds` and per-table values (cells in ground truth / prediction).
The reported runs are in `evaluation/reported_results/`: `teds_hybrid.json` (default pipeline) and, for the comparison
of OCR sources in Table 3.8, `teds_surya_only.json` and `teds_ppocrv5_only.json`. `run_pipeline_on_validation.py`
runs the Hybrid OCR configuration by default and the Surya-only configuration with `--ocr surya`.
TEDS is computed with the project's own implementation on top of the `apted` package.

The three reported files were produced **before** the current version of steps 3 and 6. Since then:
- step 3 keeps short Surya numbers (fewer than 4 digits) that no PaddleOCR box overlaps, instead of always
  dropping them, and no longer rewrites the format of Surya fallback numbers;
- step 6 keeps numbers as printed (negatives in parentheses, separators unchanged) instead of converting
  `(1.234)` to `-1.234`, so cell text can match the ground truth;
- the reported runs used a TATR confidence threshold of 0.3; `main.py` and the web demo use 0.5
  (`TABLE_STRUCT_SCORE_THRESH` in `config/settings.py`, also the default of step 5). The commands above pass
  `--score-thresh 0.3` to match the reported setting. Results at 0.5 have not been measured.

Running the commands above with the current code therefore gives different values from the reported files.

### Re-running the three OCR configurations at one or more TATR thresholds

`tools/run_teds_ocr_comparison.py` runs the OCR once (Surya, PP-OCRv5 numbers, Hybrid merge, PP-OCRv5 full text),
then, for each threshold, runs TATR once and matches the same structure with each OCR source, so TEDS-Struct is
identical across the three configurations of one threshold and only TEDS changes.

```bash
py -3.10 tools/run_teds_ocr_comparison.py --val-images validation\validation\images ^
    --gt validation\validation\labels --out teds_rerun --score-thresh 0.3 0.5
```

Output: `teds_rerun/thresh_0.3/` and `teds_rerun/thresh_0.5/`, each with `reports/teds_surya.json`,
`teds_paddle.json`, `teds_hybrid.json`; a summary table is printed at the end and stored in
`teds_rerun/run_summary.json`. Running both thresholds with the same code separates the effect of the threshold from
the later changes to steps 3 and 6 listed above. `run_pipeline_on_validation.py` also accepts `--score-thresh`.

The threshold is an inference setting of TATR (rows, columns and spanning cells below it are discarded before the
cell grid is built). It is not a parameter of TEDS, and it is unrelated to the IoU 0.5 of the YOLO mAP@0.5.

The same Surya-only configuration is available in the full pipeline: `py -3.10 main.py --ocr surya` (or
`OCR_MODE = "surya"` in `config/settings.py`). The default stays `hybrid`.

## 5. LLM text correction (Table 3.10)

Needs a Groq API key: `set GROQ_API_KEY=...` (PowerShell: `$env:GROQ_API_KEY="..."`). The models are defined in
`config/llm_models.json`; `qwen-text` and `qwen-vision` are the same model (`qwen/qwen3.8-27b`), the second one also
receives the image. The prompts are in `prompts/step8_table_system.txt` and `prompts/step8_outside_system.txt`.

```bash
# run the pipeline up to step 7 on the test pages first (section 6), then:
py -3.10 steps/step8_postprocess.py --cells pipeline_output\06_matched_cells ^
    --outside pipeline_output\08_outside_text --images pipeline_input ^
    --crops pipeline_output\04_table_crops --yolo pipeline_output\04_yolo_detect ^
    --out pipeline_output\08_postprocess --models gpt-oss-120b qwen-text qwen-vision
```

`pipeline_output/08_postprocess/report.md` is Table 3.10 (one column per model, plus "before LLM"); the reported run
is `evaluation/reported_results/step8_llm_report.md`.
LLM answers are cached in `_llm_cache/`; delete it to call the models again. With `temperature = 0` the answers
are usually, but not always, identical between runs.

## 6. Full pipeline and web demo

```bash
py -3.10 tools/pdf_to_pipeline_input.py --pdf report.pdf --company FPT --report Q1 --year 2025 --out pipeline_input
py -3.10 main.py                          # steps 1-9 (settings in config/settings.py)
py -3.10 webapp/app.py                    # web demo at http://127.0.0.1:5000
```

Steps 10-11 (number clean-up and accounting identity checks) are optional and off by default; see `README_FLOW.md`.

## Files not in this repository and related notes

- YOLOv10n weights (`models/best_model.pt`) and the TATR checkpoint (`models/model_39_VietFinTab.pth`): shared inside
  the team; `tools/data_sources.json` lists the YOLO weights with their SHA-256 but no public URL.
- The 1,000 validation table images and their cell-level labels: `validation.rar` (Test Set) submitted with the reports.
- The PP-OCRv5-only configuration of Table 3.8 (full PP-OCRv5 text, same TATR structure) is run by
  `tools/run_teds_ocr_comparison.py`.
