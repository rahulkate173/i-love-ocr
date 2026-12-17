"""
Config knobs — taken directly from ocr-pipeline-obliq.ipynb (Cell 2).
"""

FORCE_DEVICE   = None     # None = auto, or "cpu" / "cuda"
OCR_DPI        = 200      # 150 = faster, 300 = tiny print / poor scans
MAX_SIDE_PX    = 3200     # cap rendered page size so huge pages don't blow up compute
MIN_TEXT_CHARS = 40       # fewer non-space chars than this -> treat the page as scanned
GARBAGE_MAX    = 0.15     # share of junk characters allowed in a text layer
IMG_COVER_MAX  = 0.60     # page mostly covered by an image ...
IMG_MIN_CHARS  = 200      # ... and not much real text -> scanned
OCR_MIN_SCORE  = 0.5      # drop OCR boxes below this confidence
COL_GAP_FACTOR = 1.0      # gap (in line heights) that becomes a column separator " | "
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}