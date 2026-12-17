"""Flask WSGI application for iLoveOCR (Vercel entrypoint & local runner)."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

import obliq_ocr
from ocr_service import (
    SUPPORTED_EXTENSIONS,
    process_document_bytes,
    scrape_fields_from_page,
)

ROOT_DIR = Path(__file__).resolve().parent


def create_app() -> Flask:
    flask_app = Flask(
        __name__,
        template_folder=str(ROOT_DIR / "templates"),
        static_folder=str(ROOT_DIR / "static"),
        static_url_path="/static",
    )

    max_mb = float(os.environ.get("MAX_UPLOAD_MB", "4.5" if os.environ.get("VERCEL") else "25"))
    flask_app.config["MAX_CONTENT_LENGTH"] = int(max_mb * 1024 * 1024)

    @flask_app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_err):
        return (
            jsonify(
                {
                    "error": (
                        f"File exceeds the {max_mb:g} MB upload limit "
                        "(Vercel serverless requests cap at 4.5 MB)."
                    )
                }
            ),
            413,
        )

    @flask_app.get("/")
    def index():
        return render_template(
            "index.html",
            obliq_version=getattr(obliq_ocr, "__version__", "0.1.3"),
            is_vercel=bool(os.environ.get("VERCEL")),
            max_upload_mb=max_mb,
            supported_extensions=sorted(SUPPORTED_EXTENSIONS),
        )

    @flask_app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "engine": "obliq-ocr",
                "version": getattr(obliq_ocr, "__version__", "0.1.3"),
                "vercel": bool(os.environ.get("VERCEL")),
            }
        )

    @flask_app.post("/api/ocr")
    def api_ocr():
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded. Attach a PDF or image under 'file'."}), 400

        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "Please select a PDF or image file."}), 400

        try:
            file_bytes = uploaded.read()
            result = process_document_bytes(file_bytes, uploaded.filename)
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            flask_app.logger.exception("OCR processing failed")
            return jsonify({"error": f"OCR processing failed: {exc}"}), 500

    @flask_app.post("/api/scrape-fields")
    def api_scrape_fields():
        payload = request.get_json(silent=True) or {}
        fields = payload.get("fields")
        if not isinstance(fields, list) or not fields:
            return jsonify({"error": "Provide at least one bounding-box field in 'fields'."}), 400

        page_image = payload.get("page_image")
        existing_elements = payload.get("elements") or []
        page_method = payload.get("page_method") or "ocr"

        try:
            scraped = scrape_fields_from_page(
                page_image,
                fields,
                existing_elements=existing_elements,
                page_method=page_method,
            )
            return jsonify({"fields": scraped})
        except Exception as exc:
            flask_app.logger.exception("Field bounding-box scraping failed")
            return jsonify({"error": f"Field scraping failed: {exc}"}), 500

    return flask_app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=True)
