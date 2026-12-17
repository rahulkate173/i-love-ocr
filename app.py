"""FastAPI ASGI application for iLoveOCR (Vercel entrypoint & local runner)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import obliq_ocr
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from export_service import SUPPORTED_EXPORT_FORMATS, export_document
from ocr_service import (
    SUPPORTED_EXTENSIONS,
    SUPPORTED_MODES,
    process_batch_documents,
    process_document_bytes,
    scrape_fields_from_page,
)

ROOT_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("iloveocr")


class FieldBoxInput(BaseModel):
    id: Optional[str] = None
    name: Optional[str] = None
    bbox: List[float] = Field(..., min_length=4, max_length=4)


class ScrapeFieldsRequest(BaseModel):
    page_image: Optional[str] = None
    elements: List[Dict[str, Any]] = Field(default_factory=list)
    page_method: str = "ocr"
    fields: List[FieldBoxInput] = Field(..., min_length=1)


class ExportRequest(BaseModel):
    format: str
    file_name: str = "document"
    engine: str = f"obliq-ocr {getattr(obliq_ocr, '__version__', '0.1.3')}"
    device: str = "CPU"
    full_text: Optional[str] = None
    summary: Dict[str, Any] = Field(default_factory=dict)
    pages: List[Dict[str, Any]] = Field(default_factory=list)


def _get_max_upload_bytes() -> Tuple[float, int]:
    is_vercel = bool(os.environ.get("VERCEL"))
    default_mb = "4.5" if is_vercel else "100"
    max_mb = float(os.environ.get("MAX_UPLOAD_MB", default_mb))
    return max_mb, int(max_mb * 1024 * 1024)


def _too_large_message(max_mb: float) -> str:
    base = f"File exceeds the {max_mb:g} MB upload limit"
    if os.environ.get("VERCEL"):
        return f"{base} (Vercel serverless requests cap at 4.5 MB)."
    return f"{base}."


def _content_disposition(filename: str) -> str:
    ascii_safe = filename.encode("ascii", "ignore").decode("ascii").replace('"', "") or "export"
    return f"attachment; filename=\"{ascii_safe}\"; filename*=UTF-8''{quote(filename)}"


async def _read_uploads_within_limit(
    uploads: List[UploadFile], max_bytes: int, max_mb: float
) -> List[Tuple[bytes, str]]:
    items: List[Tuple[bytes, str]] = []
    total_size = 0

    for up in uploads:
        if not up or not up.filename:
            continue
        raw = await up.read()
        total_size += len(raw)
        if total_size > max_bytes:
            raise HTTPException(status_code=413, detail=_too_large_message(max_mb))
        items.append((raw, up.filename))

    return items


def create_app() -> FastAPI:
    fast_app = FastAPI(
        title="iLoveOCR",
        version="0.2.0",
        description="Free PDF & Image OCR, multi-format document converter, and bounding-box field scraper.",
    )

    fast_app.mount("/static", StaticFiles(directory=str(ROOT_DIR / "static")), name="static")
    templates = Jinja2Templates(directory=str(ROOT_DIR / "templates"))

    max_mb, max_bytes = _get_max_upload_bytes()

    @fast_app.middleware("http")
    async def enforce_content_length(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"error": _too_large_message(max_mb)},
                    )
            except ValueError:
                pass
        return await call_next(request)

    @fast_app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})

    @fast_app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "obliq_version": getattr(obliq_ocr, "__version__", "0.1.3"),
                "is_vercel": bool(os.environ.get("VERCEL")),
                "max_upload_mb": max_mb,
                "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
            },
        )

    @fast_app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "framework": "fastapi",
            "engine": "obliq-ocr",
            "version": getattr(obliq_ocr, "__version__", "0.1.3"),
            "vercel": bool(os.environ.get("VERCEL")),
            "max_upload_mb": max_mb,
            "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
            "export_formats": sorted(SUPPORTED_EXPORT_FORMATS),
            "modes": sorted(SUPPORTED_MODES),
            "paid_features_unlocked": True,
        }

    @fast_app.post("/api/ocr")
    async def api_ocr(
        file: Optional[List[UploadFile]] = File(default=None),
        files: Optional[List[UploadFile]] = File(default=None),
        mode: str = Form("standard"),
        merge: bool = Form(True),
    ):
        uploads = [*(file or []), *(files or [])]
        if not uploads:
            raise HTTPException(
                status_code=400,
                detail="No file uploaded. Attach a PDF or image under 'file' or 'files'.",
            )

        items = await _read_uploads_within_limit(uploads, max_bytes, max_mb)
        if not items:
            raise HTTPException(status_code=400, detail="Please select a PDF or image file.")

        try:
            if len(items) == 1:
                return process_document_bytes(items[0][0], items[0][1], mode=mode)
            return process_batch_documents(items, mode=mode, merge=merge)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("OCR processing failed")
            raise HTTPException(status_code=500, detail="OCR processing failed.") from exc

    @fast_app.post("/api/batch-ocr")
    async def api_batch_ocr(
        files: List[UploadFile] = File(...),
        mode: str = Form("standard"),
        merge: bool = Form(True),
    ):
        items = await _read_uploads_within_limit(files, max_bytes, max_mb)
        if not items:
            raise HTTPException(status_code=400, detail="Please select at least one PDF or image file.")

        try:
            return process_batch_documents(items, mode=mode, merge=merge)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Batch OCR processing failed")
            raise HTTPException(status_code=500, detail="Batch OCR processing failed.") from exc

    @fast_app.post("/api/scrape-fields")
    async def api_scrape_fields(payload: ScrapeFieldsRequest):
        try:
            scraped = scrape_fields_from_page(
                payload.page_image,
                [f.model_dump() for f in payload.fields],
                existing_elements=payload.elements,
                page_method=payload.page_method,
            )
            return {"fields": scraped}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Field bounding-box scraping failed")
            raise HTTPException(status_code=500, detail="Field scraping failed.") from exc

    @fast_app.post("/api/export")
    async def api_export(payload: ExportRequest):
        if not payload.pages and not payload.full_text:
            raise HTTPException(status_code=400, detail="No document pages or text provided to export.")

        try:
            content, download_name, media_type = export_document(
                payload.model_dump(), payload.format
            )
            return Response(
                content=content,
                media_type=media_type,
                headers={"Content-Disposition": _content_disposition(download_name)},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Document export failed")
            raise HTTPException(status_code=500, detail="Document export failed.") from exc

    @fast_app.post("/api/searchable-pdf")
    async def api_searchable_pdf(
        file: Optional[List[UploadFile]] = File(default=None),
        files: Optional[List[UploadFile]] = File(default=None),
        mode: str = Form("standard"),
    ):
        uploads = [*(file or []), *(files or [])]
        items = await _read_uploads_within_limit(uploads, max_bytes, max_mb)
        if not items:
            raise HTTPException(status_code=400, detail="Please upload at least one PDF or image file.")

        try:
            doc_data = (
                process_document_bytes(items[0][0], items[0][1], mode=mode)
                if len(items) == 1
                else process_batch_documents(items, mode=mode, merge=True)
            )
            content, download_name, media_type = export_document(doc_data, "pdf")
            return Response(
                content=content,
                media_type=media_type,
                headers={"Content-Disposition": _content_disposition(download_name)},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Searchable PDF generation failed")
            raise HTTPException(status_code=500, detail="Searchable PDF generation failed.") from exc

    return fast_app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        reload=os.environ.get("UVICORN_RELOAD") == "1",
    )
