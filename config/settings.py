"""
FINANCIAL TABLE PIPELINE - SETTINGS
Edit these values before running the pipeline.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # project folder; every default path below is relative to it

# ─────────────────────────────────────────────────────────────
#  📂  I/O PATHS
# ─────────────────────────────────────────────────────────────

# Input folder with the financial report page images
INPUT_DIR = ROOT / "pipeline_input"

# Root folder for every intermediate and final output
OUTPUT_BASE_DIR = ROOT / "pipeline_output"

# ─────────────────────────────────────────────────────────────
#  🖥️  GPU / HARDWARE
# ─────────────────────────────────────────────────────────────

GPU_DEVICE  = 0        # 0 = first GPU, -1 = CPU
BATCH_SIZE  = 4        # raise it if you have VRAM to spare
USE_FLOAT16 = True     # float16 saves VRAM and is faster

# ─────────────────────────────────────────────────────────────
#  🔀  OCR MODE
# ─────────────────────────────────────────────────────────────

# "hybrid" (default): Surya for text + PP-OCRv5 for numbers (steps 1, 2, 3).
#     Chosen because, in the OCR comparison, Surya was best on text and PP-OCRv5 best on numbers.
# "surya": Surya only (step 1); steps 2-3 are skipped and step 6 reads the Surya lines directly.
#     On the 1,000 table images of the evaluation set this mode scored a HIGHER table TEDS than hybrid (0.916 vs 0.872).
# Can be overridden per run with:  main.py --ocr surya
OCR_MODE = "hybrid"

# ─────────────────────────────────────────────────────────────
#  🔤  SURYA OCR
# ─────────────────────────────────────────────────────────────

SURYA_SINGLE_FILE = ""   # "" = process the whole folder

# ─────────────────────────────────────────────────────────────
#  🔢  PADDLE OCR (numbers)
# ─────────────────────────────────────────────────────────────

PADDLE_LANG          = "vi"   # recognition language
PADDLE_USE_ANGLE_CLS = True   # text angle classification (unused by PaddleOCR 3.x)

# ─────────────────────────────────────────────────────────────
#  🔀  MERGER (Surya + Paddle)
# ─────────────────────────────────────────────────────────────

MERGER_ROW_TOLERANCE = 10   # px: y difference <= this → same line
MERGER_MIN_BBOX_AREA = 200  # px²: smaller boxes are noise and skipped

# ─────────────────────────────────────────────────────────────
#  📦  YOLO (table detection)
# ─────────────────────────────────────────────────────────────

# YOLO weights trained on financial tables
YOLO_MODEL_PATH  = ROOT / "models" / "best_model.pt"
YOLO_CONF_THRESH = 0.5    # confidence threshold
YOLO_IOU_THRESH  = 0.45   # IoU threshold for NMS
YOLO_IMG_SIZE    = 1280   # inference image size (px)
YOLO_DEVICE      = "cpu"    # "0" = GPU 0, "cpu" = CPU

# ─────────────────────────────────────────────────────────────
#  🏗️  TABLE STRUCTURE RECOGNITION
# ─────────────────────────────────────────────────────────────

TABLE_STRUCT_MODEL_PATH = ROOT / "models" / "model_39_VietFinTab.pth"
TABLE_STRUCT_DEVICE     = "cpu"    # "cpu" or "cuda"
TABLE_STRUCT_SCORE_THRESH = 0.5

# ─────────────────────────────────────────────────────────────
#  📄  MARKDOWN OUTPUT
# ─────────────────────────────────────────────────────────────

MD_SKIP_EMPTY_ROWS = True   # skip completely empty rows

# ===== LAYOUT OF THE TEXT OUTSIDE TABLES =====
# NOTE: currently unused - step7_markdown.py has its own constants with the same values

LAYOUT_ROW_GAP = 25           # px: boxes closer than this in y → same line
LAYOUT_THRESHOLD = 0.20       # box centre > (1 + threshold) * page centre → right, otherwise left
LAYOUT_LINE_WIDTH = 104       # characters in a full line
LAYOUT_MAX_COLUMNS_WARNING = 20  # more columns than this → warning

# ─────────────────────────────────────────────────────────────
#  ⚙️  PIPELINE CONTROL
# ─────────────────────────────────────────────────────────────

# Turn steps on/off (True = run, False = skip). Steps 8/9/10: RUN_STEP_POSTPROCESS / _CONSOLIDATE / _LLM_CLEANUP
RUN_STEP_SURYA     = True
RUN_STEP_PADDLE    = True
RUN_STEP_MERGER    = True
RUN_STEP_YOLO      = True
RUN_STEP_STRUCTURE = True
RUN_STEP_MATCH     = True
RUN_STEP_MARKDOWN  = True

# Existing output files: skip (True) or redo (False)
SKIP_EXISTING = True

# Supported input image formats
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

# ─────────────────────────────────────────────────────────────
#  📁  INTERMEDIATE OUTPUT FOLDERS (derived from OUTPUT_BASE_DIR)
# ─────────────────────────────────────────────────────────────

def get_dirs():
    """All output folders."""
    base = OUTPUT_BASE_DIR
    return {
        "surya":     base / "01_surya_ocr",
        "paddle":    base / "02_paddle_numbers",
        "merged":    base / "03_merged_ocr",
        "crops":     base / "04_table_crops",
        "structure": base / "05_table_structure",
        "matched":   base / "06_matched_cells",
        "markdown":  base / "07_markdown_tables",
        "outside":   base / "08_outside_text",
        "yolo":      base / "04_yolo_detect",
        "logs":      base / "logs",
    }