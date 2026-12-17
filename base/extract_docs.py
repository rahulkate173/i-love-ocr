"""
Core pipeline functions — taken directly from ocr-pipeline-obliq.ipynb (Cell 4).

Public API consumed by run.py:
    init_ocr_engine(force_device)  → (engine, device)   [re-exported from engine]
    extract_document(path, ocr_engine, device)           → DocResult
    save_result(res, out_dir)                            → (json_path, txt_path)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pymupdf
from PIL import Image, ImageOps, ImageSequence

from base.config import (
    COL_GAP_FACTOR,
    GARBAGE_MAX,
    IMG_COVER_MAX,
    IMG_EXT,
    IMG_MIN_CHARS,
    MAX_SIDE_PX,
    MIN_TEXT_CHARS,
    OCR_DPI,
)

# Re-export so run.py can do: from base.extract_docs import init_ocr_engine
from base.engine import init_ocr_engine  # noqa: F401


# --------------------------------------------------------------------------- #
# Data models (Cell 4)
# --------------------------------------------------------------------------- #

@dataclass
class PageResult:
    page: int
    method: str                  # "text_layer" | "ocr" | "blank"
    reason: str
    text: str
    n_chars: int
    confidence: Optional[float]  # mean OCR score, None for text layer
    seconds: float


@dataclass
class DocResult:
    source: str
    device: str
    pages: list = field(default_factory=list)

    def full_text(self) -> str:
        parts = [f"===== PAGE {p.page} [{p.method}] =====\n{p.text}" for p in self.pages]
        return "\n\n".join(parts)

    def to_dict(self):
        return {"source": self.source, "device": self.device, "pages": [asdict(p) for p in self.pages]}


# --------------------------------------------------------------------------- #
# Helper functions (Cell 4)
# --------------------------------------------------------------------------- #

def words_to_lines(items, gap_factor=COL_GAP_FACTOR):
    """items: list of (x0, y0, x1, y1, text). Returns text with one line per visual row.
    Big horizontal gaps become ' | ' so table columns stay separated."""
    items = [it for it in items if it[4].strip()]
    if not items:
        return ""
    items.sort(key=lambda t: ((t[1] + t[3]) / 2, t[0]))
    lines, cur, cur_y, cur_h = [], [], None, None
    for it in items:
        yc, h = (it[1] + it[3]) / 2, max(it[3] - it[1], 1.0)
        if cur and abs(yc - cur_y) <= 0.6 * cur_h:
            cur.append(it)
            n = len(cur)
            cur_y = cur_y + (yc - cur_y) / n
            cur_h = max(cur_h, h) if n < 3 else cur_h
        else:
            if cur:
                lines.append(cur)
            cur, cur_y, cur_h = [it], yc, h
    if cur:
        lines.append(cur)

    out = []
    for ln in lines:
        ln.sort(key=lambda t: t[0])
        h = float(np.median([max(t[3] - t[1], 1.0) for t in ln]))
        s = ln[0][4]
        for prev, nxt in zip(ln, ln[1:]):
            gap = nxt[0] - prev[2]
            s += (" | " if gap > gap_factor * h else " ") + nxt[4]
        out.append(s.strip())
    return "\n".join(out)


def _garbage_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 1.0
    bad = sum(1 for c in chars if c == "\ufffd" or (ord(c) < 32) or 0xE000 <= ord(c) <= 0xF8FF)
    bad += 3 * text.count("(cid:")
    return min(bad / len(chars), 1.0)


def _image_cover(page) -> float:
    """Fraction of the page area covered by embedded images."""
    area = page.rect.width * page.rect.height
    if area <= 0:
        return 0.0
    try:
        covered = sum(pymupdf.Rect(i["bbox"]).intersect(page.rect).get_area() for i in page.get_image_info())
    except Exception:
        return 0.0
    return min(covered / area, 1.0)


def triage_page(page):
    """Return (use_text_layer: bool, reason: str)."""
    text = page.get_text("text")
    n = len(re.sub(r"\s", "", text))
    if n < MIN_TEXT_CHARS:
        return False, f"only {n} text chars"
    g = _garbage_ratio(text)
    if g > GARBAGE_MAX:
        return False, f"garbled text layer ({g:.0%} junk)"
    cover = _image_cover(page)
    if cover > IMG_COVER_MAX and n < IMG_MIN_CHARS:
        return False, f"full-page image + thin text ({n} chars)"
    return True, f"{n} chars, image cover {cover:.0%}"


def text_layer_extract(page) -> str:
    words = [(w[0], w[1], w[2], w[3], w[4]) for w in page.get_text("words")]
    return words_to_lines(words)


def _fit(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= MAX_SIDE_PX:
        return img
    s = MAX_SIDE_PX / m
    return np.array(Image.fromarray(img).resize((int(w * s), int(h * s)), Image.LANCZOS))


def render_page(page) -> np.ndarray:
    pix = page.get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
    return _fit(img)


def is_blank(img: np.ndarray) -> bool:
    g = img.mean(axis=2)
    return g.std() < 3.0


def ocr_extract(img: np.ndarray, ocr_engine):
    """Returns (text, mean_confidence). Boxes are regrouped into lines."""
    result, _ = ocr_engine(img)
    if not result:
        return "", None
    items, scores = [], []
    for box, txt, score in result:
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        items.append((min(xs), min(ys), max(xs), max(ys), txt))
        scores.append(float(score))
    return words_to_lines(items), float(np.mean(scores))


def iter_pages(path: Path):
    """Yield (page_no, pdf_page_or_None, image_array_or_None)."""
    if path.suffix.lower() in IMG_EXT:
        im = Image.open(path)
        for i, frame in enumerate(ImageSequence.Iterator(im), start=1):
            frame = ImageOps.exif_transpose(frame.convert("RGB"))
            yield i, None, _fit(np.array(frame))
    else:
        doc = pymupdf.open(path)
        if doc.needs_pass:
            raise ValueError(f"{path.name} is password protected")
        for i, page in enumerate(doc, start=1):
            yield i, page, None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def extract_document(path, ocr_engine=None, device: str = "cpu", verbose=True) -> DocResult:
    """Extract text from every page of a PDF or image.

    Parameters mirror the notebook's extract_document() plus an explicit
    *ocr_engine* and *device* so run.py can pass them in.
    """
    if ocr_engine is None:
        ocr_engine, device = init_ocr_engine()

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    res = DocResult(source=path.name, device=device.upper())

    for no, page, img in iter_pages(path):
        t0 = time.perf_counter()
        if page is not None:
            use_text, reason = triage_page(page)
            if use_text:
                text = text_layer_extract(page)
                pr = PageResult(no, "text_layer", reason, text, len(text), None, time.perf_counter() - t0)
                res.pages.append(pr)
                if verbose:
                    print(f"page {no:>3}: text_layer  {pr.seconds*1000:7.1f} ms  ({reason})")
                continue
            img = render_page(page)
        else:
            reason = "image file"

        if is_blank(img):
            pr = PageResult(no, "blank", reason + ", blank page", "", 0, None, time.perf_counter() - t0)
        else:
            text, conf = ocr_extract(img, ocr_engine)
            pr = PageResult(no, "ocr", reason, text, len(text), conf, time.perf_counter() - t0)

        res.pages.append(pr)
        if verbose:
            c = f"conf {pr.confidence:.2f}" if pr.confidence is not None else ""
            print(f"page {no:>3}: {pr.method:<11} {pr.seconds*1000:7.1f} ms  ({reason}) {c}")

    return res


def save_result(res: DocResult, out_dir="outputs"):
    """Save JSON + TXT outputs. Returns (json_path, txt_path)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(res.source).stem
    json_path = out / f"{stem}.json"
    txt_path  = out / f"{stem}.txt"
    json_path.write_text(json.dumps(res.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    txt_path.write_text(res.full_text(), encoding="utf-8")
    return json_path, txt_path


print("pipeline functions ready")