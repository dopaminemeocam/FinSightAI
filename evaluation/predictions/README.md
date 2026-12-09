# OCR outputs on the 1,000 evaluation images

One JSON per image, `{"ocr": [{"text": "...", "bbox": [x1, y1, x2, y2]}, ...]}`, as produced for Tables 3.1-3.3.
Score them against the ground truth with `evaluation/ocr/evaluate_ocr.py` (or `evaluate_ocr_jiwer.py`) and
`evaluation/ocr/evaluate_bbox.py`.

| Folder | Model |
|---|---|
| `tesseract/` | Tesseract (pytesseract) |
| `easyocr/` | EasyOCR |
| `vietocr/` | VietOCR (with the OpenCV line finder of `run_models/vietocr_recognize.py`) |

The images are 1,000 table images from statements of 13 listed companies (EVF, FPT, HAG, HPG, MB, PVD, PVS, SSI,
TPB, VIN, VJC, VNM, VTB); file names are the image names. The ground truth is in `data/ocr_labels/`. The other models' outputs can be regenerated with the scripts in `evaluation/ocr/run_models/`.
