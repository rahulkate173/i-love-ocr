"""
OCR engine initialisation — taken from ocr-pipeline-obliq.ipynb (Cells 2 & 3).

Detects ONNX Runtime providers and builds a RapidOCR instance once;
the module-level `ocr_engine` and `USE_CUDA` / `device` are imported by
extract_docs.py.
"""

import onnxruntime as ort
from rapidocr_onnxruntime import RapidOCR

from base.config import FORCE_DEVICE, OCR_MIN_SCORE


# --------------------------------------------------------------------------- #
# Device detection (Cell 2)
# --------------------------------------------------------------------------- #
providers = ort.get_available_providers()
cuda_ok = "CUDAExecutionProvider" in providers
USE_CUDA = cuda_ok if FORCE_DEVICE is None else (FORCE_DEVICE == "cuda" and cuda_ok)

if FORCE_DEVICE == "cuda" and not cuda_ok:
    print("WARNING: cuda requested but CUDAExecutionProvider is not available, falling back to CPU")

print("ONNX Runtime providers:", providers)
print("OCR device:", "CUDA" if USE_CUDA else "CPU")


# --------------------------------------------------------------------------- #
# Engine builder (Cell 3)
# --------------------------------------------------------------------------- #
def build_ocr(use_cuda: bool) -> RapidOCR:
    kw = dict(
        det_use_cuda=use_cuda, cls_use_cuda=use_cuda, rec_use_cuda=use_cuda,
        det_limit_side_len=1280, det_limit_type="max",
        det_model_path=None, cls_model_path=None, rec_model_path=None,
        text_score=OCR_MIN_SCORE,
    )
    try:
        return RapidOCR(**kw)
    except Exception as e:
        print("OCR init failed on requested device:", repr(e)[:200], "-> using CPU")
        kw.update(det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False)
        return RapidOCR(**kw)


def init_ocr_engine(force_device: str | None = None):
    """Return (ocr_engine, device_str) — matches the call in run.py.

    If *force_device* is provided it overrides the module-level FORCE_DEVICE /
    USE_CUDA resolved at import time.
    """
    if force_device is not None:
        use_cuda = (force_device.lower() == "cuda") and cuda_ok
        if force_device.lower() == "cuda" and not cuda_ok:
            print("WARNING: cuda requested but CUDAExecutionProvider is not available, falling back to CPU")
    else:
        use_cuda = USE_CUDA

    engine = build_ocr(use_cuda)
    device = "cuda" if use_cuda else "cpu"
    print("OCR engine ready")
    return engine, device