# Contributing to iLoveOCR

Thank you for your interest in contributing to **iLoveOCR**! Whether you are fixing a bug, improving the bounding-box field scraper UI, or optimizing Vercel serverless deployment, contributions are welcome.

## Project Setup

**Prerequisites:** Python `3.10–3.12` (tested on `3.12`) and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/rahulkate173/i-love-ocr.git
cd i-love-ocr
uv sync
```

Run the FastAPI app locally:

```bash
uv run python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Running Tests

Before opening a pull request, run the test suite and check that `uv.lock` is in sync:

```bash
uv lock --check
uv run pytest -v
```

## Making Changes

1. Fork the repository and create a new branch from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. Keep changes focused and clean:
   - Use `obliq-ocr` (`obliq_ocr`) for document triage, text-layer extraction, and RapidOCR inference in `ocr_service.py`.
   - Keep `opencv-python-headless` (and avoid introducing `opencv-python`) so Vercel serverless deployments work without `libGL.so.1`.
   - Avoid committing personal or confidential documents; use synthetic PDFs/images in tests.
3. Verify `uv run pytest -v` passes.
4. Commit using clear messages (e.g. `feat: ...`, `fix: ...`, `docs: ...`) and open a Pull Request against `main`.

## Reporting Bugs & Requesting Features

- Use the [GitHub Issues](https://github.com/rahulkate173/i-love-ocr/issues) templates for bug reports or feature requests.
- For OCR engine-level bugs (text-layer triage, `words_to_lines`, RapidOCR model behavior), please check or open an issue on [OBLIQ-in/obliq-OCR](https://github.com/OBLIQ-in/obliq-OCR) as well.
