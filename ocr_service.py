"""OCR, handwriting enhancement, batch/merge, and bounding-box field scraping service."""

from __future__ import annotations

import base64
import binascii
import gc
import io
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pillow_heif = None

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

EXTRA_IMG_EXTENSIONS = {".heic", ".heif", ".gif", ".ico", ".ppm", ".pgm", ".pbm", ".tga"}
SUPPORTED_EXTENSIONS = {".pdf", *IMG_EXTENSIONS, *EXTRA_IMG_EXTENSIONS}
SUPPORTED_MODES = {"standard", "handwriting", "force_ocr"}

PREVIEW_DPI_DIGITAL = 150
HANDWRITING_OCR_DPI = 300
MAX_HANDWRITING_SIDE_PX = 3200
MAX_PREVIEW_SIDE_SMALL = 1400
MAX_PREVIEW_SIDE_LARGE = 1100


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _sanitize_filename(filename: Optional[str]) -> str:
    raw = (filename or "document.pdf").strip()
    leaf = re.split(r"[/\\]", raw)[-1]
    return leaf or "document.pdf"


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


def _render_pdf_page_for_mode(pdf_page: Any, mode: str) -> np.ndarray:
    if mode == "handwriting":
        pix = pdf_page.get_pixmap(dpi=HANDWRITING_OCR_DPI, colorspace=pymupdf.csRGB, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
        return fit_image(img, max_side=MAX_HANDWRITING_SIDE_PX)
    return render_page(pdf_page)


def _enhance_for_handwriting(img: np.ndarray) -> np.ndarray:
    """Enhance faint strokes & uneven lighting using LAB CLAHE + gentle sharpening."""
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = img

    h, w = rgb.shape[:2]
    if max(h, w) < 1200:
        scale = min(1600.0 / max(h, w, 1), 2.5)
        rgb = cv2.resize(
            rgb,
            (max(int(w * scale), 1), max(int(h * scale), 1)),
            interpolation=cv2.INTER_CUBIC,
        )

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)
    return sharpened


def decode_data_url(data_url: str) -> np.ndarray:
    """Decode a base64 image data URL into an RGB uint8 NumPy array."""
    if not isinstance(data_url, str) or not data_url.strip():
        raise ValueError("Invalid or empty image data URL.")
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Malformed base64 image payload.") from exc

    try:
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            return np.array(rgb)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Could not decode image payload.") from exc


def _get_engine(force_device: Optional[str] = None):
    env_device = os.environ.get("OBLIQ_OCR_DEVICE")
    target = force_device or env_device or ("cpu" if os.environ.get("VERCEL") else None)
    use_cuda = detect_device(force=target)
    engine = get_ocr_engine(use_cuda=use_cuda)
    return engine, ("CUDA" if use_cuda else "CPU")


def _analyze_page_layout(text: str, elements: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute lightweight layout metrics (lines, table rows, words)."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    table_rows = sum(1 for ln in lines if " | " in ln)
    return {
        "line_count": len(lines),
        "table_row_count": table_rows,
        "has_tables": table_rows > 0,
        "word_count": len(elements) if elements else sum(len(ln.split()) for ln in lines),
    }


def _iter_extra_image_frames(path: Path):
    """Yield (page_no, None, rgb_ndarray) for extended image formats (HEIC, GIF, etc.)."""
    try:
        with Image.open(path) as im:
            for idx, frame in enumerate(ImageSequence.Iterator(im), start=1):
                transposed = ImageOps.exif_transpose(frame.convert("RGB"))
                yield idx, None, fit_image(np.array(transposed), max_side=MAX_HANDWRITING_SIDE_PX)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not read image '{path.name}': {exc}") from exc


def _unlink_temp(tmp_path: Optional[Path]) -> None:
    if tmp_path is None or not tmp_path.exists():
        return
    try:
        tmp_path.unlink()
    except PermissionError:
        gc.collect()
        try:
            tmp_path.unlink()
        except OSError:
            pass
    except OSError:
        pass


def _max_pages_limit() -> Optional[int]:
    if os.environ.get("MAX_PAGES_PER_REQUEST"):
        try:
            val = int(os.environ["MAX_PAGES_PER_REQUEST"])
            return val if val > 0 else None
        except ValueError:
            return None
    if os.environ.get("VERCEL"):
        return int(os.environ.get("MAX_PAGES_VERCEL", "25"))
    return None


def process_document_bytes(
    file_bytes: bytes,
    filename: str,
    *,
    mode: str = "standard",
    force_device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the obliq-ocr pipeline on uploaded PDF or image bytes."""
    clean_mode = (mode or "standard").strip().lower()
    if clean_mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported OCR mode '{mode}'. Supported: {', '.join(sorted(SUPPORTED_MODES))}")

    safe_name = _sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext or 'unknown'}'. Supported: {supported}")
    if not file_bytes:
        raise ValueError(f"Uploaded file '{safe_name}' is empty.")

    ocr_engine, device_label = _get_engine(force_device=force_device)

    tmp_path: Optional[Path] = None
    t_start = time.perf_counter()

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(file_bytes)
            tmp_path = Path(tmp.name)

        page_count_hint = 1
        max_pages = _max_pages_limit()
        if ext == ".pdf":
            try:
                with pymupdf.open(str(tmp_path)) as doc_probe:
                    if doc_probe.needs_pass:
                        raise ValueError(f"'{safe_name}' is password-protected.")
                    page_count_hint = max(len(doc_probe), 1)
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(f"'{safe_name}' is not a valid PDF document.") from exc

            if max_pages is not None and page_count_hint > max_pages:
                raise ValueError(
                    f"'{safe_name}' has {page_count_hint} pages, exceeding the {max_pages}-page limit per serverless request."
                )

        preview_max_side = MAX_PREVIEW_SIDE_SMALL if page_count_hint <= 4 else MAX_PREVIEW_SIDE_LARGE
        preview_quality = 82 if page_count_hint <= 4 else 72

        page_results: List[PageResult] = []
        pages_payload: List[Dict[str, Any]] = []

        page_iter = (
            _iter_extra_image_frames(tmp_path)
            if ext in EXTRA_IMG_EXTENSIONS
            else iter_pages(tmp_path)
        )

        for page_no, pdf_page, img in page_iter:
            if max_pages is not None and page_no > max_pages:
                break

            t0 = time.perf_counter()
            norm_elements: List[Dict[str, Any]] = []

            if pdf_page is not None:
                use_text, reason = (
                    (False, "forced OCR mode")
                    if clean_mode == "force_ocr"
                    else triage_page(pdf_page)
                )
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
                            "source_file": safe_name,
                            "source_page": page_no,
                            "method": "text_layer",
                            "reason": reason,
                            "text": text,
                            "n_chars": len(text),
                            "confidence": None,
                            "seconds": round(elapsed, 4),
                            "width": prev_w,
                            "height": prev_h,
                            "preview_url": preview_url,
                            "layout": _analyze_page_layout(text, norm_elements),
                            "elements": norm_elements,
                        }
                    )
                    continue

                img = _render_pdf_page_for_mode(pdf_page, clean_mode)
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
                        "source_file": safe_name,
                        "source_page": page_no,
                        "method": "blank",
                        "reason": pr.reason,
                        "text": "",
                        "n_chars": 0,
                        "confidence": None,
                        "seconds": round(elapsed, 4),
                        "width": prev_w,
                        "height": prev_h,
                        "preview_url": preview_url,
                        "layout": _analyze_page_layout("", []),
                        "elements": [],
                    }
                )
            else:
                ocr_input = _enhance_for_handwriting(img) if clean_mode == "handwriting" else img
                ocr_h, ocr_w = ocr_input.shape[:2]
                text, raw_elements, conf = ocr_extract(ocr_input, ocr_engine)
                norm_elements = [
                    {
                        "text": el.text,
                        "bbox": _normalize_bbox(el.bbox, float(ocr_w), float(ocr_h)),
                        "confidence": round(el.confidence, 4) if el.confidence is not None else None,
                    }
                    for el in raw_elements
                    if el.text.strip()
                ]
                elapsed = time.perf_counter() - t0
                eff_reason = f"{reason}, handwriting enhance" if clean_mode == "handwriting" else reason
                pr = PageResult(
                    page=page_no,
                    method="ocr",
                    reason=eff_reason,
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
                        "source_file": safe_name,
                        "source_page": page_no,
                        "method": "ocr",
                        "reason": eff_reason,
                        "text": text,
                        "n_chars": len(text),
                        "confidence": round(conf, 4) if conf is not None else None,
                        "seconds": round(elapsed, 4),
                        "width": prev_w,
                        "height": prev_h,
                        "preview_url": preview_url,
                        "layout": _analyze_page_layout(text, norm_elements),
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
            "mode": clean_mode,
            "total_seconds": round(total_seconds, 3),
            "summary": {
                "total_pages": len(page_results),
                "ocr_pages": sum(p.method == "ocr" for p in page_results),
                "text_layer_pages": sum(p.method == "text_layer" for p in page_results),
                "blank_pages": sum(p.method == "blank" for p in page_results),
                "total_chars": sum(p.n_chars for p in page_results),
                "mean_confidence": mean_conf,
                "tables_detected": sum(
                    1 for p in pages_payload if p["layout"]["has_tables"]
                ),
            },
            "full_text": doc_res.full_text(),
            "pages": pages_payload,
        }
    finally:
        _unlink_temp(tmp_path)


def process_batch_documents(
    items: List[Tuple[bytes, str]],
    *,
    mode: str = "standard",
    merge: bool = True,
    force_device: Optional[str] = None,
) -> Dict[str, Any]:
    """Process multiple PDFs and images in one batch and optionally merge them."""
    if not items:
        raise ValueError("Provide at least one PDF or image file.")

    if len(items) == 1 and not merge:
        single = process_document_bytes(items[0][0], items[0][1], mode=mode, force_device=force_device)
        return single

    t_start = time.perf_counter()
    docs: List[Dict[str, Any]] = []
    merged_pages: List[Dict[str, Any]] = []
    full_text_parts: List[str] = []
    page_counter = 1

    for raw_bytes, fname in items:
        doc = process_document_bytes(raw_bytes, fname, mode=mode, force_device=force_device)
        docs.append(
            {
                "file_name": doc["file_name"],
                "summary": doc["summary"],
                "total_seconds": doc["total_seconds"],
                "pages": doc["pages"] if not merge else [],
            }
        )
        for p in doc["pages"]:
            page_copy = dict(p)
            orig_page = page_copy.get("source_page") or page_copy.get("page", 1)
            page_copy["source_file"] = doc["file_name"]
            page_copy["source_page"] = orig_page
            page_copy["page"] = page_counter
            merged_pages.append(page_copy)
            full_text_parts.append(
                f"===== PAGE {page_counter} [{page_copy['method']}] ({doc['file_name']} p.{orig_page}) =====\n{page_copy['text']}"
            )
            page_counter += 1

    total_seconds = time.perf_counter() - t_start
    confs = [p["confidence"] for p in merged_pages if p.get("confidence") is not None]
    mean_conf = round(float(np.mean(confs)), 4) if confs else None

    first_doc = docs[0]
    merged_name = (
        first_doc["file_name"]
        if len(docs) == 1
        else f"merged_{len(docs)}_files.pdf"
    )

    result: Dict[str, Any] = {
        "file_name": merged_name,
        "device": "CUDA" if force_device == "cuda" else _get_engine(force_device=force_device)[1],
        "engine": f"obliq-ocr {getattr(obliq_ocr, '__version__', '0.1.3')}",
        "mode": (mode or "standard").strip().lower(),
        "batch_count": len(docs),
        "merged": merge,
        "total_seconds": round(total_seconds, 3),
        "summary": {
            "total_pages": len(merged_pages),
            "ocr_pages": sum(p["method"] == "ocr" for p in merged_pages),
            "text_layer_pages": sum(p["method"] == "text_layer" for p in merged_pages),
            "blank_pages": sum(p["method"] == "blank" for p in merged_pages),
            "total_chars": sum(p["n_chars"] for p in merged_pages),
            "mean_confidence": mean_conf,
            "tables_detected": sum(1 for p in merged_pages if p["layout"]["has_tables"]),
        },
        "full_text": "\n\n".join(full_text_parts),
        "pages": merged_pages,
        "batch_files": [
            {
                "file_name": d["file_name"],
                "summary": d["summary"],
                "total_seconds": d["total_seconds"],
            }
            for d in docs
        ],
    }
    if not merge:
        result["documents"] = docs
    return result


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
        if not isinstance(el, dict):
            continue
        eb = el.get("bbox")
        txt = str(el.get("text") or "").strip()
        if not isinstance(eb, (list, tuple)) or len(eb) != 4 or not txt:
            continue
        try:
            ex0, ey0, ex1, ey1 = [float(v) for v in eb]
        except (TypeError, ValueError):
            continue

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
                try:
                    confs.append(float(el["confidence"]))
                except (TypeError, ValueError):
                    pass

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
    """Scrape text for user-defined bounding-box fields on a page."""
    if not fields:
        return []

    img_arr: Optional[np.ndarray] = None
    if page_image_data_url:
        img_arr = decode_data_url(page_image_data_url)
        img_h, img_w = img_arr.shape[:2]
    else:
        img_w, img_h = 1000, 1400

    ocr_engine = None
    elements = existing_elements or []
    results: List[Dict[str, Any]] = []

    for idx, f in enumerate(fields):
        if not isinstance(f, dict):
            raise ValueError("Each field entry must be an object.")
        raw_bbox = f.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            raise ValueError(f"Field '{f.get('name', idx + 1)}' must have a 4-element bbox.")
        try:
            nx0, ny0, nx1, ny1 = [_clamp01(float(v)) for v in raw_bbox]
        except (TypeError, ValueError) as exc:
            raise ValueError("Bounding box coordinates must be numeric.") from exc

        bx0, bx1 = min(nx0, nx1), max(nx0, nx1)
        by0, by1 = min(ny0, ny1), max(ny0, ny1)
        norm_box = [round(bx0, 5), round(by0, 5), round(bx1, 5), round(by1, 5)]

        field_id = str(f.get("id") or f"field-{idx + 1}")
        field_name = str(f.get("name") or f"Field {idx + 1}").strip()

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

        # 3. Fallback (or rescue if compressed crop returned truncated fragment) to high-res OCR elements
        if elements and page_method != "text_layer":
            elem_text, elem_conf, count = _extract_from_elements(
                norm_box, elements, img_w, img_h
            )
            if count > 0 and elem_text and (
                not text or len(text) < len(elem_text) * 0.5
            ):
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
