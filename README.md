# iLoveOCR

[![CI](https://github.com/rahulkate173/i-love-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/rahulkate173/i-love-ocr/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Powered by obliq-ocr](https://img.shields.io/pypi/v/obliq-ocr?label=obliq-ocr)](https://pypi.org/project/obliq-ocr/)

Free, login-free PDF & image OCR with interactive bounding-box field scraping, built with **Flask** and **[obliq-ocr](https://pypi.org/project/obliq-ocr/)**.

## Features

- **Hybrid OCR**: Extracts digital PDF text layers via PyMuPDF and routes scanned pages & images (`PDF`, `JPG`, `PNG`, `TIFF`, `BMP`, `WebP`) through RapidOCR.
- **Bounding Box Field Scraper**: Draw custom field boxes on any page, scrape values via `/api/scrape-fields`, and export JSON, CSV, or annotated PNGs.
- **Stateless**: No login, database, or file storage.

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

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under the [MIT License](LICENSE).
