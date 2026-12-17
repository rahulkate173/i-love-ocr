"""Tests for the iLoveOCR FastAPI app, obliq-ocr pipeline, exports, and batching."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import openpyxl
import pymupdf
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pptx import Presentation

from app import app, create_app

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture()
def client():
    with TestClient(app) as test_client:
        yield test_client


def _make_sample_invoice_png() -> bytes:
    img = Image.new("RGB", (800, 320), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 40), "TAX INVOICE", fill="black")
    draw.text((40, 100), "INVOICE NO: INV-2026-8841", fill="black")
    draw.text((40, 160), "GSTIN: 27AAFCM3153Q1Z0", fill="black")
    draw.text((40, 220), "GRAND TOTAL: 14500.00", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_blank_png() -> bytes:
    img = Image.new("RGB", (400, 400), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_encrypted_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret Document")
    data = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()
    return data


def test_home_and_health(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"OCR PDF" in resp.data if hasattr(resp, "data") else b"OCR PDF" in resp.content
    assert b"obliq-ocr" in resp.content
    assert b"/static/css/styles.css" in resp.content
    assert b"/static/js/app.js" in resp.content
    assert b"https://github.com/rahulkate173/i-love-ocr" in resp.content

    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert data["framework"] == "fastapi"
    assert data["engine"] == "obliq-ocr"
    assert data["paid_features_unlocked"] is True
    assert set(["docx", "xlsx", "pptx", "pdf", "md", "html", "epub", "txt", "json", "csv"]).issubset(
        set(data["export_formats"])
    )


def test_ocr_validation_errors(client, monkeypatch):
    resp_missing = client.post("/api/ocr")
    assert resp_missing.status_code == 400

    resp_empty = client.post(
        "/api/ocr",
        files={"file": ("empty.png", io.BytesIO(b""), "image/png")},
    )
    assert resp_empty.status_code == 400
    assert "empty" in resp_empty.json()["error"].lower()

    resp_bad_ext = client.post(
        "/api/ocr",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert resp_bad_ext.status_code == 400
    assert "Unsupported file type" in resp_bad_ext.json()["error"]

    resp_locked = client.post(
        "/api/ocr",
        files={"file": ("locked.pdf", io.BytesIO(_make_encrypted_pdf()), "application/pdf")},
    )
    assert resp_locked.status_code == 400
    assert "password-protected" in resp_locked.json()["error"]

    # Oversized upload check (413)
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.001")
    small_limit_app = create_app()
    with TestClient(small_limit_app) as limited_client:
        resp_big = limited_client.post(
            "/api/ocr",
            files={"file": ("big.png", io.BytesIO(b"x" * 5000), "image/png")},
        )
        assert resp_big.status_code == 413
        assert "upload limit" in resp_big.json()["error"].lower()


def test_ocr_pdf_digital_text_layer_and_bbox_scraping(client):
    pdf_path = FIXTURES_DIR / "mastercard-working.pdf"
    assert pdf_path.exists()

    with pdf_path.open("rb") as f:
        resp = client.post(
            "/api/ocr",
            files={"file": ("mastercard-working.pdf", f, "application/pdf")},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["file_name"] == "mastercard-working.pdf"
    assert data["summary"]["total_pages"] == 4
    assert data["summary"]["text_layer_pages"] == 4
    assert "doc_result" not in data
    assert len(data["pages"]) == 4
    assert data["pages"][0]["preview_url"].startswith("data:image/jpeg;base64,")
    assert len(data["pages"][0]["elements"]) > 0
    assert "Caldera" in data["full_text"]

    # Scrape a full-page box on digital page -> uses text_layer_bbox
    page0 = data["pages"][0]
    scrape_resp = client.post(
        "/api/scrape-fields",
        json={
            "page_image": page0["preview_url"],
            "page_method": page0["method"],
            "elements": page0["elements"],
            "fields": [{"id": "all", "name": "page_body", "bbox": [0.0, 0.0, 1.0, 1.0]}],
        },
    )
    assert scrape_resp.status_code == 200
    scraped = scrape_resp.json()["fields"]
    assert scraped[0]["method"] == "text_layer_bbox"
    assert len(scraped[0]["text"]) > 20


def test_ocr_image_handwriting_and_bounding_box_scraping(client):
    png_bytes = _make_sample_invoice_png()
    resp = client.post(
        "/api/ocr",
        files={"file": ("invoice.png", io.BytesIO(png_bytes), "image/png")},
        data={"mode": "handwriting"},
    )
    assert resp.status_code == 200
    ocr_data = resp.json()
    assert ocr_data["mode"] == "handwriting"
    assert ocr_data["summary"]["ocr_pages"] == 1
    page = ocr_data["pages"][0]
    assert page["method"] == "ocr"
    assert len(page["elements"]) >= 3

    scrape_resp = client.post(
        "/api/scrape-fields",
        json={
            "page_image": page["preview_url"],
            "page_method": page["method"],
            "elements": page["elements"],
            "fields": [
                {"id": "f1", "name": "invoice_no", "bbox": [0.02, 0.25, 0.9, 0.45]},
                {"id": "f2", "name": "grand_total", "bbox": [0.02, 0.62, 0.9, 0.82]},
            ],
        },
    )
    assert scrape_resp.status_code == 200
    fields = scrape_resp.json()["fields"]
    assert len(fields) == 2
    assert "8841" in fields[0]["text"]
    assert "14500" in fields[1]["text"]

    # Bad base64 returns 400 instead of 500
    bad_img_resp = client.post(
        "/api/scrape-fields",
        json={
            "page_image": "data:image/jpeg;base64,!!!not-base64!!!",
            "page_method": "ocr",
            "elements": [],
            "fields": [{"id": "f1", "name": "x", "bbox": [0.1, 0.1, 0.5, 0.5]}],
        },
    )
    assert bad_img_resp.status_code == 400

    # Empty fields list rejected cleanly
    empty_fields_resp = client.post(
        "/api/scrape-fields",
        json={"page_image": None, "fields": []},
    )
    assert empty_fields_resp.status_code == 422


def test_blank_image_and_extended_gif_format(client):
    blank_resp = client.post(
        "/api/ocr",
        files={"file": ("blank.png", io.BytesIO(_make_blank_png()), "image/png")},
    )
    assert blank_resp.status_code == 200
    assert blank_resp.json()["summary"]["blank_pages"] == 1
    assert blank_resp.json()["pages"][0]["method"] == "blank"

    # Extended format (.gif) converted via Pillow
    gif_img = Image.new("RGB", (600, 180), "white")
    draw = ImageDraw.Draw(gif_img)
    draw.text((30, 60), "HELLO GIF OCR 2026", fill="black")
    gif_buf = io.BytesIO()
    gif_img.save(gif_buf, format="GIF")
    gif_resp = client.post(
        "/api/ocr",
        files={"file": ("sample.gif", io.BytesIO(gif_buf.getvalue()), "image/gif")},
    )
    assert gif_resp.status_code == 200
    assert gif_resp.json()["summary"]["total_pages"] == 1


def test_batch_ocr_merge_and_all_free_exports(client):
    png_bytes = _make_sample_invoice_png()
    resp = client.post(
        "/api/batch-ocr",
        files=[
            ("files", ("inv1.png", io.BytesIO(png_bytes), "image/png")),
            ("files", ("inv2.png", io.BytesIO(png_bytes), "image/png")),
        ],
        data={"mode": "standard", "merge": "true"},
    )
    assert resp.status_code == 200
    batch_data = resp.json()
    assert batch_data["batch_count"] == 2
    assert batch_data["merged"] is True
    assert batch_data["summary"]["total_pages"] == 2
    assert len(batch_data["batch_files"]) == 2

    # Inject a table row to verify table reconstruction in DOCX / XLSX / MD / HTML
    export_payload = {
        "file_name": batch_data["file_name"],
        "engine": batch_data["engine"],
        "device": batch_data["device"],
        "full_text": batch_data["full_text"],
        "summary": batch_data["summary"],
        "pages": [
            {
                **batch_data["pages"][0],
                "text": "TAX INVOICE\nItem | Qty | Amount\nWidget A | 2 | 500.00",
            },
            batch_data["pages"][1],
        ],
    }

    # 1. Word (.docx)
    docx_resp = client.post("/api/export", json={**export_payload, "format": "docx"})
    assert docx_resp.status_code == 200
    doc = DocxDocument(io.BytesIO(docx_resp.content))
    assert len(doc.tables) >= 1

    # 2. Excel (.xlsx)
    xlsx_resp = client.post("/api/export", json={**export_payload, "format": "xlsx"})
    assert xlsx_resp.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_resp.content))
    assert "Combined" in wb.sheetnames
    assert "Page 1" in wb.sheetnames

    # 3. PowerPoint (.pptx)
    pptx_resp = client.post("/api/export", json={**export_payload, "format": "pptx"})
    assert pptx_resp.status_code == 200
    prs = Presentation(io.BytesIO(pptx_resp.content))
    assert len(prs.slides) == 2

    # 4. Searchable Dual-Layer PDF (.pdf)
    pdf_resp = client.post("/api/export", json={**export_payload, "format": "pdf"})
    assert pdf_resp.status_code == 200
    with pymupdf.open(stream=pdf_resp.content, filetype="pdf") as pdf_doc:
        assert len(pdf_doc) == 2
        extracted = pdf_doc[0].get_text("text")
        assert "8841" in extracted or "INVOICE" in extracted

    # 5. Markdown, HTML, CSV, TXT, JSON, ePub
    md_resp = client.post("/api/export", json={**export_payload, "format": "md"})
    assert md_resp.status_code == 200
    assert "| Item | Qty | Amount |" in md_resp.text

    html_resp = client.post("/api/export", json={**export_payload, "format": "html"})
    assert html_resp.status_code == 200
    assert "<table>" in html_resp.text

    csv_resp = client.post("/api/export", json={**export_payload, "format": "csv"})
    assert csv_resp.status_code == 200
    assert "Widget A" in csv_resp.text

    txt_resp = client.post("/api/export", json={**export_payload, "format": "txt"})
    assert txt_resp.status_code == 200
    assert "PAGE 1" in txt_resp.text

    json_resp = client.post("/api/export", json={**export_payload, "format": "json"})
    assert json_resp.status_code == 200
    assert "layout" in json_resp.json()["pages"][0]

    epub_resp = client.post("/api/export", json={**export_payload, "format": "epub"})
    assert epub_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(epub_resp.content)) as zf:
        assert "mimetype" in zf.namelist()
        assert "OEBPS/content.opf" in zf.namelist()


def test_direct_searchable_pdf_endpoint(client):
    png_bytes = _make_sample_invoice_png()
    resp = client.post(
        "/api/searchable-pdf",
        files={"file": ("scan.png", io.BytesIO(png_bytes), "image/png")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    with pymupdf.open(stream=resp.content, filetype="pdf") as pdf_doc:
        assert len(pdf_doc) == 1
        assert "INVOICE" in pdf_doc[0].get_text("text")
