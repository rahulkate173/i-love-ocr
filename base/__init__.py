# base/__init__.py
"""OCR extraction package — backed by RapidOCR + PyMuPDF."""

from base.engine import init_ocr_engine
from base.extract_docs import DocResult, PageResult, extract_document, save_result

__all__ = [
    "init_ocr_engine",
    "extract_document",
    "save_result",
    "DocResult",
    "PageResult",
]