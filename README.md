# iLoveOCR

[![CI](https://github.com/rahulkate173/i-love-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/rahulkate173/i-love-ocr/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Powered by obliq-ocr](https://img.shields.io/pypi/v/obliq-ocr?label=obliq-ocr)](https://pypi.org/project/obliq-ocr/)

Free, login-free PDF & Image OCR, multi-format document converter, and Bounding Box Field Scraper inspired by iLovePDF & iLoveOCR, built with **FastAPI** and **[obliq-ocr](https://pypi.org/project/obliq-ocr/)**, configured for **Vercel** deployment.

Repository: [github.com/rahulkate173/i-love-ocr](https://github.com/rahulkate173/i-love-ocr)

## Features

- **Full Document Scraping (`obliq-ocr`)**: Page-aware hybrid pipeline — extracts digital PDF text layers via PyMuPDF in milliseconds and automatically routes scanned pages & images (`PDF`, `JPG`, `PNG`, `HEIC`, `TIFF`, `BMP`, `WebP`, `GIF`) through RapidOCR (`PP-OCR`), with optional **Handwriting & High-Accuracy** enhancement mode.
- **Unlimited Batch OCR & Merge**: Upload multiple PDFs and images at once and merge them into a single session for extraction and export.
- **All Export Formats Free**: Export to **Searchable Dual-Layer PDF**, **Word (`.docx`)**, **Excel (`.xlsx`)**, **PowerPoint (`.pptx`)**, **Markdown (`.md`)**, **HTML**, **ePub**, **CSV**, **JSON**, and **TXT** with table/layout reconstruction.
- **Bounding Box Field Scraper**: Interactive canvas below the text output where you can inspect detected `obliq-ocr` boxes, draw custom named field bounding boxes (`invoice_no`, `gstin`, `total`, etc.), scrape exact values via `/api/scrape-fields`, and export JSON, CSV, or an annotated PNG with bounding boxes rendered onto the image.
- **Zero Login & Stateless**: Free to use, no database, credits, or persistent storage required.

## Project Structure

```text
app.py              # FastAPI ASGI entrypoint (Vercel zero-config & local Uvicorn runner)
ocr_service.py      # obliq-ocr document, handwriting, batch/merge & field scraping service
export_service.py   # Multi-format exporter (DOCX, XLSX, PPTX, Searchable PDF, MD, HTML, ePub)
templates/
  index.html        # iLovePDF-styled UI
static/
  css/styles.css
  js/app.js
tests/
  test_app.py       # Pytest suite covering PDF, image OCR & field scraping
vercel.json         # Vercel function duration & file exclusion config
pyproject.toml      # Python 3.12 + uv dependencies (uses opencv-python-headless)
uv.lock             # Locked dependency graph for Vercel's uv builder
requirements.txt    # Pip-compatible dependency list
```

## Run Locally

```bash
git clone https://github.com/rahulkate173/i-love-ocr.git
cd i-love-ocr
uv sync
uv run python app.py
```

Open `http://127.0.0.1:5000`.

Run tests:

```bash
uv run pytest -v
```

## Deploy to Vercel

1. Push this repository to GitHub (`.venv/` is gitignored).
2. Import `rahulkate173/i-love-ocr` in the [Vercel Dashboard](https://vercel.com/) or run `vercel --prod`.
3. Vercel automatically detects `app.py`, `pyproject.toml`, `uv.lock`, `.python-version` (`3.12`), and `vercel.json`.

> **Note on Vercel Serverless Limits:** Standard Vercel serverless requests/responses cap at **4.5 MB** payload size. Keep uploaded files under 4.5 MB when hosted on Vercel. If the uncompressed Python bundle approaches 500 MB on your Vercel plan, set `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` in your Vercel Project Environment Variables.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue or pull request.

## License

This project is licensed under the [MIT License](LICENSE). Note that `obliq-ocr` uses PyMuPDF, which is separately dual-licensed under AGPL-3.0 or an Artifex commercial license (see `obliq-ocr`'s [THIRD_PARTY_NOTICES](https://github.com/OBLIQ-in/obliq-OCR/blob/main/THIRD_PARTY_NOTICES)).
