# Financial Table Pipeline

Extracts the tables and text of Vietnamese financial reports (BCTC) from PDFs / page images into Markdown and JSON.
See `README_FLOW.md` for the end-to-end flow, commands and result folders, and `REPRODUCE.md` for how to
reproduce every result table of the report (data, model files, commands).

## License

- **Code**: GNU Affero General Public License v3.0 (AGPL-3.0) - see [`LICENSE`](LICENSE).
  You may use, modify and redistribute it; if you distribute it or run a modified version as a network service,
  you must release your source code under the same licence.
- **Data** (`data/ocr_labels/`, `data/yolo_labels/`): Creative Commons Attribution 4.0 (CC BY 4.0) -
  see [`data/LICENSE.md`](data/LICENSE.md). You may reuse it for any purpose with credit to the FinSightAI team.

## Layout

```
pipeline_full/
├── main.py                 ← ENTRY POINT (steps 1..9, step 10 optional)
├── LICENSE                 ← code licence (AGPL-3.0)
├── requirements.txt
├── requirements-lock.txt
├── requirements-eval.txt
├── REPRODUCE.md            ← how to reproduce the report's results
├── config/
│   ├── settings.py         ← SETTINGS (paths, GPU, model files...)
│   └── llm_models.json     ← LLM models for step 8
├── steps/                  ← the pipeline, one file per step
│   ├── step1_surya_ocr.py … step7_markdown.py   (OCR, tables, per-page markdown)
│   ├── step8_postprocess.py    ← scoring + LLM text fixes + complete markdown
│   ├── step9_consolidate.py    ← per-report JSON/MD
│   ├── step10_llm_cleanup.py   ← step 10 (geometry / text LLM)
│   ├── step10_vision.py        ← step 10 (vision model)
│   └── step11_final.py         ← complete report with the clean step 10 tables
├── prompts/                ← every LLM prompt as a .txt file (see prompts/README.md)
├── utils/
│   ├── common.py           ← shared helpers (JSON I/O, bbox, table grid, logging, project paths)
│   ├── llm_client.py       ← OpenAI-compatible LLM client (steps 8 and 10)
│   └── prompts.py          ← load_prompt(): reads prompts/*.txt
├── tools/                  ← stand-alone scripts: PDF → images, TEDS evaluation, run comparisons, diagnostics,
│                             download_data.py + data_sources.json (data and weights that are not in git)
├── data/tt200_reference.csv  ← official TT200 code list (step 10)
├── data/ocr_labels/       ← OCR ground truth of the 1,000 evaluation images (text + bbox per line)
├── data/yolo_labels/      ← YOLO layout labels of 3,595 pages (0 = company, 1 = report, 2 = table)
├── data/LICENSE.md        ← data licence (CC BY 4.0)
├── models/                 ← model weights (best_model.pt, model_39_VietFinTab.pth) - not in git
├── training/yolo/          ← Colab notebook that trained best_model.pt
├── evaluation/
│   ├── ocr/                ← evaluate_ocr.py / evaluate_ocr_jiwer.py (CER / WER / Number Accuracy, Table 3.3),
│                             evaluate_bbox.py (precision / recall / IoU / Merge Error Rate, Table 3.5),
│                             run_models/ (one script per OCR model -> JSON for the two scripts)
│   ├── predictions/        ← OCR outputs of Tesseract, EasyOCR and VietOCR on the 1,000 images
│   └── reported_results/   ← raw result files behind the numbers in the report
├── tests/                  ← tests that need no GPU / API key
└── webapp/                 ← localhost web demo (Flask)
```

Every script can be run from the project folder, e.g. `py -3.10 steps/step9_consolidate.py ...` or
`py -3.10 tools/teds_eval.py ...` (or as a module: `py -3.10 -m tools.teds_eval ...`).

## Install

```bash
# exact environment of the results (Windows, CUDA 12.8)
py -3.10 -m pip install --no-deps -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
# or: direct dependencies only
py -3.10 -m pip install -r requirements.txt
py -3.10 -m pip install table-transformer==1.0.6 --no-deps
```
`table-transformer` pins old versions of torch / numpy / Pillow, so it is installed without its dependencies
(they are listed in `requirements.txt`). PDFs are rendered with PyMuPDF - Poppler is not needed.

## Data and model weights

Model weights and datasets are not in git. List what is needed and fetch what is public:

```bash
py -3.10 tools/download_data.py --list
py -3.10 tools/download_data.py --all
```

`tools/data_sources.json` says where each file goes and its checksum.
The Table Transformer checkpoint for step 5 (`model_39_VietFinTab.pth`, fine-tuned on VietFinTab) is not included:
it is shared separately; put it at `models/model_39_VietFinTab.pth`.

The datasets (`data/ocr_labels/` and `data/yolo_labels/`) are released under **CC BY 4.0**
(see `data/LICENSE.md`).

## Settings

Edit `config/settings.py` (defaults are relative to the project folder `ROOT`; put the model files in `models/`):

```python
INPUT_DIR               = ROOT / "pipeline_input"                     # input images
OUTPUT_BASE_DIR         = ROOT / "pipeline_output"                    # outputs
YOLO_MODEL_PATH         = ROOT / "models" / "best_model.pt"
TABLE_STRUCT_MODEL_PATH = ROOT / "models" / "model_39_VietFinTab.pth"
```

## Run

```bash
python main.py                                   # full run
python main.py --steps 1 2 3                     # some steps only
python main.py --input D:\reports --output D:\output
python main.py --no-skip                         # redo existing outputs
python main.py --steps 6 7 --no-skip             # combined
python main.py --ocr surya                       # Surya only (steps 2-3 skipped)
```

### OCR mode

The default is **hybrid**: Surya reads the text (step 1), PP-OCRv5 re-reads the numbers (step 2) and step 3 merges
them. The group chose this combination because, in the OCR comparison, Surya was the most accurate model on text
and PP-OCRv5 on numbers.

`--ocr surya` (or `OCR_MODE = "surya"` in `config/settings.py`) runs **Surya only**: steps 2-3 are skipped and
step 6 reads `01_surya_ocr/` directly. On the 1,000 table images of the evaluation set this mode scored a *higher* table TEDS than
hybrid (0.926 vs 0.892), so it is kept as an option; see the report for the analysis. The web demo accepts the same
switch: `python webapp/run_job.py --job-dir <job> --ocr surya`.

## Output

```
pipeline_output/
├── 01_surya_ocr/          per image: text + bbox
├── 02_paddle_numbers/     per image: numbers + bbox
├── 03_merged_ocr/         merged (Surya text + Paddle numbers)
├── 04_yolo_detect/        table positions per image
├── 04_table_crops/        one image per table
├── 05_table_structure/    rows/cols/spans per table
├── 06_matched_cells/      cells with their text
├── 07_markdown_tables/    per-page .md
├── 08_outside_text/       text outside the tables
├── 08_postprocess/ ... final_reports/ ... (see README_FLOW.md)
└── logs/                  per-step logs
```

## File naming

| File | Meaning |
|------|---------|
| `FPT_Q1_2025_3.png` | page 3 of report `<COMPANY>_<REPORT>_<YEAR>` |
| `FPT_Q1_2025_3.json` | OCR / detection of that page |
| `FPT_Q1_2025_3_table_00.jpg` | crop of table 0 of that page |
| `FPT_Q1_2025_3_table_00.json` | structure / cells of that table |
| `FPT_Q1_2025_3_outside.json` | text outside the tables of that page |

## Notes

- The YOLO model (`YOLO_MODEL_PATH`) must be trained to detect financial tables.
- The Table Transformer model (`TABLE_STRUCT_MODEL_PATH`) is a Table Transformer structure checkpoint (`.pth`).
- Surya and PaddleOCR download their models on the first run (a few minutes).
- `--steps 6 7` re-runs only matching + markdown once OCR and structure exist.