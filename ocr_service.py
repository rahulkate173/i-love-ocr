"""OCR and bounding-box field scraping service powered by obliq-ocr."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymupdf
from PIL import Image

import obliq_ocr
from obliq_ocr.core import DocResult, PageResult
from obliq_ocr.engine import detect_device, get_ocr_engine
from obliq_ocr.parser import (
    IMG_EXTENSIONS,
    iter_pages,
    ocr_extract,
    render_page,
    text_layer_extract,
    triage_page,
)
from obliq_ocr.utils import fit_image, is_blank_image, words_to_lines

SUPPORTED_EXTENSIONS = {".pdf", *IMG_EXTENSIONS}
PREVIEW_DPI_DIGITAL = 150
MAX_PREVIEW_SIDE_SMALL = 1400
MAX_PREVIEW_SIDE_LARGE = 1100


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _normalize_bbox(bbox: List[float], width: float, height: float) -> List[float]:
    if width <= 0 or height <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    x0, y0, x1, y1 = bbox
    nx0 = _clamp01(min(x0, x1) / width)
    ny0 = _clamp01(min(y0, y1) / height)
    nx1 = _clamp01(max(x0, x1) / width)
    ny1 = _clamp01(max(y0, y1) / height)
    return [round(nx0, 5), round(ny0, 5), round(nx1, 5), round(ny1, 5)]


def _encode_preview_jpeg(img: np.ndarray, max_side: int, quality: int) -> Tuple[str, int, int]:
    """Resize RGB ndarray to fit *max_side* and return (data_url, width, height)."""
    preview_arr = fit_image(img, max_side=max_side)
    pil_img = Image.fromarray(preview_arr)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    h, w = preview_arr.shape[:2]
    return f"data:image/jpeg;base64,{b64}", int(w), int(h)


def _render_digital_preview(pdf_page: Any) -> np.ndarray:
    """Rasterise a digital PDF page for UI preview and bounding-box overlay."""
    pix = pdf_page.get_pixmap(dpi=PREVIEW_DPI_DIGITAL, colorspace=pymupdf.csRGB, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)


def _decode_data_url(data_url: str) -> np.ndarray:
    """Decode a base64 image data URL into an RGB uint8 NumPy array."""
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url
    raw = base64.b64decode(encoded)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        return np.array(rgb)


def _get_engine(force_device: Optional[str] = None):
    env_device = os.environ.get("OBLIQ_OCR_DEVICE")
    target = force_device or env_device or ("cpu" if os.environ.get("VERCEL") else None)
    use_cuda = detect_device(force=target)
    engine = get_ocr_engine(use_cuda=use_cuda)
    return engine, ("CUDA" if use_cuda else "CPU")


def process_document_bytes(
    file_bytes: bytes,
    filename: str,
    *,
    force_device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the obliq-ocr pipeline on uploaded PDF or image bytes.

    Returns a dictionary containing the canonical obliq-ocr DocResult,
    per-page preview images, and normalized [0..1] bounding-box elements.
    """
    safe_name = Path(filename or "document.pdf").name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext or 'unknown'}'. Supported: {supported}")
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    ocr_engine, device_label = _get_engine(force_device=force_device)

    tmp_path: Optional[Path] = None
    t_start = time.perf_counter()

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(file_bytes)
            tmp_path = Path(tmp.name)

        # Peek page count for PDFs to adapt preview size and keep Vercel payloads compact
        page_count_hint = 1
        if ext == ".pdf":
            with pymupdf.open(str(tmp_path)) as doc_probe:
                if doc_probe.needs_pass:
                    raise ValueError(f"'{safe_name}' is password-protected.")
                page_count_hint = max(len(doc_probe), 1)

        preview_max_side = MAX_PREVIEW_SIDE_SMALL if page_count_hint <= 4 else MAX_PREVIEW_SIDE_LARGE
        preview_quality = 82 if page_count_hint <= 4 else 72

        page_results: List[PageResult] = []
        pages_payload: List[Dict[str, Any]] = []

        for page_no, pdf_page, img in iter_pages(tmp_path):
            t0 = time.perf_counter()
            norm_elements: List[Dict[str, Any]] = []

            if pdf_page is not None:
                use_text, reason = triage_page(pdf_page)
                if use_text:
                    text, raw_elements = text_layer_extract(pdf_page)
                    pw = float(pdf_page.rect.width)
                    ph = float(pdf_page.rect.height)
                    norm_elements = [
                        {
                            "text": el.text,
                            "bbox": _normalize_bbox(el.bbox, pw, ph),
                            "confidence": el.confidence,
                        }
                        for el in raw_elements
                        if el.text.strip()
                    ]
                    preview_arr = _render_digital_preview(pdf_page)
                    preview_url, prev_w, prev_h = _encode_preview_jpeg(
                        preview_arr, preview_max_side, preview_quality
                    )
                    elapsed = time.perf_counter() - t0
                    pr = PageResult(
                        page=page_no,
                        method="text_layer",
                        reason=reason,
                        text=text,
                        n_chars=len(text),
                        confidence=None,
                        seconds=elapsed,
                    )
                    page_results.append(pr)
                    pages_payload.append(
                        {
                            "page": page_no,
                            "method": "text_layer",
                            "reason": reason,
                            "text": text,
                            "n_chars": len(text),
                            "confidence": None,
                            "seconds": round(elapsed, 4),
                            "width": prev_w,
                            "height": prev_h,
                            "preview_url": preview_url,
                            "elements": norm_elements,
                        }
                    )
                    continue

                img = render_page(pdf_page)
            else:
                reason = "image file"

            if img is None:
                continue

            img_h, img_w = img.shape[:2]
            if is_blank_image(img):
                elapsed = time.perf_counter() - t0
                pr = PageResult(
                    page=page_no,
                    method="blank",
                    reason=reason + ", blank page",
                    text="",
                    n_chars=0,
                    confidence=None,
                    seconds=elapsed,
                )
                preview_url, prev_w, prev_h = _encode_preview_jpeg(
                    img, preview_max_side, preview_quality
                )
                page_results.append(pr)
                pages_payload.append(
                    {
                        "page": page_no,
                        "method": "blank",
                        "reason": pr.reason,
                        "text": "",
                        "n_chars": 0,
                        "confidence": None,
                        "seconds": round(elapsed, 4),
                        "width": prev_w,
                        "height": prev_h,
                        "preview_url": preview_url,
                        "elements": [],
                    }
                )
            else:
                text, raw_elements, conf = ocr_extract(img, ocr_engine)
                norm_elements = [
                    {
                        "text": el.text,
                        "bbox": _normalize_bbox(el.bbox, float(img_w), float(img_h)),
                        "confidence": round(el.confidence, 4) if el.confidence is not None else None,
                    }
                    for el in raw_elements
                    if el.text.strip()
                ]
                elapsed = time.perf_counter() - t0
                pr = PageResult(
                    page=page_no,
                    method="ocr",
                    reason=reason,
                    text=text,
                    n_chars=len(text),
                    confidence=conf,
                    seconds=elapsed,
                )
                preview_url, prev_w, prev_h = _encode_preview_jpeg(
                    img, preview_max_side, preview_quality
                )
                page_results.append(pr)
                pages_payload.append(
                    {
                        "page": page_no,
                        "method": "ocr",
                        "reason": reason,
                        "text": text,
                        "n_chars": len(text),
                        "confidence": round(conf, 4) if conf is not None else None,
                        "seconds": round(elapsed, 4),
                        "width": prev_w,
                        "height": prev_h,
                        "preview_url": preview_url,
                        "elements": norm_elements,
                    }
                )

        doc_res = DocResult(source=safe_name, device=device_label, pages=page_results)
        total_seconds = time.perf_counter() - t_start

        confs = [p.confidence for p in page_results if p.confidence is not None]
        mean_conf = round(float(np.mean(confs)), 4) if confs else None

        return {
            "file_name": safe_name,
            "device": doc_res.device,
            "engine": f"obliq-ocr {getattr(obliq_ocr, '__version__', '0.1.3')}",
            "total_seconds": round(total_seconds, 3),
            "summary": {
                "total_pages": len(page_results),
                "ocr_pages": sum(p.method == "ocr" for p in page_results),
                "text_layer_pages": sum(p.method == "text_layer" for p in page_results),
                "blank_pages": sum(p.method == "blank" for p in page_results),
                "total_chars": sum(p.n_chars for p in page_results),
                "mean_confidence": mean_conf,
            },
            "full_text": doc_res.full_text(),
            "doc_result": doc_res.to_dict(),
            "pages": pages_payload,
        }
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _extract_from_elements(
    box: List[float],
    elements: List[Dict[str, Any]],
    img_w: int,
    img_h: int,
) -> Tuple[str, Optional[float], int]:
    """Assemble text from pre-extracted obliq-ocr elements overlapping *box*."""
    bx0, by0, bx1, by1 = box
    tol = 0.004
    matched_boxes = []
    confs: List[float] = []

    for el in elements:
        eb = el.get("bbox")
        txt = (el.get("text") or "").strip()
        if not eb or len(eb) != 4 or not txt:
            continue
        ex0, ey0, ex1, ey1 = eb
        cx = (ex0 + ex1) / 2.0
        cy = (ey0 + ey1) / 2.0
        center_inside = (bx0 - tol <= cx <= bx1 + tol) and (by0 - tol <= cy <= by1 + tol)

        ix0, iy0 = max(bx0, ex0), max(by0, ey0)
        ix1, iy1 = min(bx1, ex1), min(by1, ey1)
        inter_area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        el_area = max((ex1 - ex0) * (ey1 - ey0), 1e-9)

        if center_inside or (inter_area / el_area) >= 0.45:
            matched_boxes.append(
                (ex0 * img_w, ey0 * img_h, ex1 * img_w, ey1 * img_h, txt)
            )
            if el.get("confidence") is not None:
                confs.append(float(el["confidence"]))

    if not matched_boxes:
        return "", None, 0

    text = words_to_lines(matched_boxes)
    mean_conf = round(float(np.mean(confs)), 4) if confs else None
    return text, mean_conf, len(matched_boxes)


def scrape_fields_from_page(
    page_image_data_url: Optional[str],
    fields: List[Dict[str, Any]],
    *,
    existing_elements: Optional[List[Dict[str, Any]]] = None,
    page_method: str = "ocr",
    force_device: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Scrape text for user-defined bounding-box fields on a page.

    Uses obliq-ocr's words_to_lines over matching digital text-layer elements
    when available, and runs obliq-ocr's RapidOCR engine directly on cropped
    bounding-box regions for scanned/image pages or fallback extraction.
    """
    if not fields:
        return []

    img_arr: Optional[np.ndarray] = None
    if page_image_data_url:
        img_arr = _decode_data_url(page_image_data_url)
        img_h, img_w = img_arr.shape[:2]
    else:
        img_w, img_h = 1000, 1400

    ocr_engine = None
    elements = existing_elements or []
    results: List[Dict[str, Any]] = []

    for idx, f in enumerate(fields):
        raw_bbox = f.get("bbox") or [0, 0, 0, 0]
        if len(raw_bbox) != 4:
            continue
        nx0, ny0, nx1, ny1 = [
            _clamp01(float(v)) for v in raw_bbox
        ]
        bx0, bx1 = min(nx0, nx1), max(nx0, nx1)
        by0, by1 = min(ny0, ny1), max(ny0, ny1)
        norm_box = [round(bx0, 5), round(by0, 5), round(bx1, 5), round(by1, 5)]

        field_id = f.get("id") or f"field-{idx + 1}"
        field_name = (f.get("name") or f"Field {idx + 1}").strip()

        text = ""
        conf: Optional[float] = None
        used_method = "none"

        # 1. Try pre-extracted digital text layer elements first if digital PDF
        if page_method == "text_layer" and elements:
            elem_text, elem_conf, count = _extract_from_elements(
                norm_box, elements, img_w, img_h
            )
            if count > 0 and elem_text:
                text = elem_text
                conf = elem_conf
                used_method = "text_layer_bbox"

        # 2. Run targeted obliq-ocr RapidOCR on the cropped box for scans/images or fallback
        if not text and img_arr is not None:
            pad = 4
            px0 = max(0, int(bx0 * img_w) - pad)
            py0 = max(0, int(by0 * img_h) - pad)
            px1 = min(img_w, int(bx1 * img_w) + pad)
            py1 = min(img_h, int(by1 * img_h) + pad)

            if px1 - px0 >= 4 and py1 - py0 >= 4:
                crop = img_arr[py0:py1, px0:px1]
                ch, cw = crop.shape[:2]
                # Upscale very small single-line field crops so PP-OCR detector catches them
                if ch < 64 or cw < 120:
                    scale = max(64 / max(ch, 1), 120 / max(cw, 1), 1.0)
                    scale = min(scale, 3.0)
                    pil_crop = Image.fromarray(crop).resize(
                        (max(int(cw * scale), 1), max(int(ch * scale), 1)),
                        Image.Resampling.LANCZOS,
                    )
                    crop = np.array(pil_crop)

                if ocr_engine is None:
                    ocr_engine, _ = _get_engine(force_device=force_device)

                crop_text, _, crop_conf = ocr_extract(crop, ocr_engine)
                if crop_text:
                    text = crop_text
                    conf = round(crop_conf, 4) if crop_conf is not None else None
                    used_method = "ocr_crop"

        # 3. Fallback to intersecting OCR elements if crop OCR missed
        if not text and elements:
            elem_text, elem_conf, count = _extract_from_elements(
                norm_box, elements, img_w, img_h
            )
            if count > 0:
                text = elem_text
                conf = elem_conf
                used_method = "ocr_elements_bbox"

        results.append(
            {
                "id": field_id,
                "name": field_name,
                "bbox": norm_box,
                "text": text,
                "confidence": conf,
                "method": used_method,
            }
        )

    return results
