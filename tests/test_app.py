"""Tests for the webOcr Flask app and obliq-ocr integration."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from app import app

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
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


def test_home_and_health(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"OCR PDF" in resp.data
    assert b"web" in resp.data and b"Ocr" in resp.data
    assert b"iLoveOCR" not in resp.data
    assert b"iLovePDF" not in resp.data
    assert b"obliq-ocr" in resp.data
    assert b"https://github.com/rahulkate173/webocr" in resp.data
    assert b"https://static.cloudflareinsights.com/beacon.min.js" in resp.data
    assert b"1174eca917724baa912e70a877626bf3" in resp.data

    styles_resp = client.get("/static/css/styles.css")
    assert styles_resp.status_code == 200
    assert b"#4f46e5" in styles_resp.data
    assert b"#e5322d" not in styles_resp.data
    assert b"iLovePDF" not in styles_resp.data

    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.get_json()
    assert data["status"] == "ok"
    assert data["engine"] == "obliq-ocr"


def test_ocr_rejects_missing_or_unsupported_file(client):
    resp_empty = client.post("/api/ocr")
    assert resp_empty.status_code == 400

    resp_bad_ext = client.post(
        "/api/ocr",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert resp_bad_ext.status_code == 400
    assert "Unsupported file type" in resp_bad_ext.get_json()["error"]


def test_ocr_pdf_digital_text_layer(client):
    pdf_path = ROOT_DIR / "mastercard-working.pdf"
    assert pdf_path.exists()

    with pdf_path.open("rb") as f:
        resp = client.post(
            "/api/ocr",
            data={"file": (f, "mastercard-working.pdf")},
            content_type="multipart/form-data",
        )

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["file_name"] == "mastercard-working.pdf"
    assert data["summary"]["total_pages"] == 4
    assert data["summary"]["text_layer_pages"] == 4
    assert len(data["pages"]) == 4
    assert data["pages"][0]["preview_url"].startswith("data:image/jpeg;base64,")
    assert len(data["pages"][0]["elements"]) > 0
    assert "Caldera" in data["full_text"]


def test_ocr_image_and_bounding_box_field_scraping(client):
    png_bytes = _make_sample_invoice_png()
    resp = client.post(
        "/api/ocr",
        data={"file": (io.BytesIO(png_bytes), "invoice.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    ocr_data = resp.get_json()
    assert ocr_data["summary"]["ocr_pages"] == 1
    page = ocr_data["pages"][0]
    assert page["method"] == "ocr"
    assert len(page["elements"]) >= 3

    # Scrape two bounding-box fields on the same image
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
    fields = scrape_resp.get_json()["fields"]
    assert len(fields) == 2
    assert "8841" in fields[0]["text"]
    assert "14500" in fields[1]["text"]
