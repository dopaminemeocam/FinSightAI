# BCTC pipeline flow (steps 1 → 9 in one command, step 10 is a toggle)

```
PDF/images → 1 Surya OCR → 2 Paddle numbers → 3 Merger → 4 YOLO → 5 TATR → 6 Match → 7 per-page Markdown
           → 8 Score → LLM text fix → score again → MERGE into one complete markdown   (final_reports/)
           → 9 Consolidate per report (JSON)                                         (09_consolidated_reports/)
           → 10 [OFF by default] clean the numbers of the 3 core statements          (10_*/)
```

## Run
```
py -3.10 main.py --pdf BCTC.pdf --company FPT --report Q1 --year 2025   # one report (PDF) → steps 1..9
py -3.10 main.py                                                        # images already in INPUT_DIR → steps 1..9
py -3.10 main.py --step10                                               # + step 10 (y coordinates, no API)
py -3.10 main.py --step10 --step10-mode vision --step10-model qwen/qwen3.8-27b   # step 10 with a vision model
py -3.10 main.py --from-step 6                                          # re-run steps 6 to 9
py -3.10 main.py --no-llm                                               # step 8 without the LLM
```
Step 8 uses the model(s) with `"default": true` in `config/llm_models.json`; without an API key it runs without the LLM.

## Web demo
`py -3.10 webapp/app.py` → http://127.0.0.1:5000. Upload one or more PDFs (each PDF is processed as its own report,
named `D01_WEB_2025`, `D02_WEB_2025`, …) or several page images (one report). The result view has a document picker
when several PDFs were uploaded; the downloaded Markdown contains every document. Limits: `BCTC_MAX_FILES` (default 20)
PDFs and `BCTC_MAX_PAGES` (default 120) pages in total per run.

## Results
| Folder | Content |
|---|---|
| `final_reports/<BCTC>.md` | **Complete report**: outside text + tables in reading order |
| `08_postprocess/` | scores before/after the LLM, edit log, one folder per model, original version (`original/`) |
| `09_consolidated_reports/` | JSON/MD of the tables per statement (balance sheet, income, cash flow, notes…) |
| `10_*/` | (step 10 only) cleaned tables of the 3 core statements + identity checks |
| `final_reports_clean/<BCTC>.md` | (step 10 only) complete report whose 3 core statements are the clean tables, numbers as 1.234.567, identity-check appendix; duplicate tables dropped |
| `pipeline_meta_report.json` | summary of the whole run |

## Tests (no GPU / API needed)
Run from the project folder: `py -3.10 tests/test_main_flow.py` (likewise `test_step8_mock.py`, `test_step8_order.py`,
`test_step10_mock.py`, `test_step11_final.py`, `test_vision_mock.py`, `test_ratelimit.py`).
