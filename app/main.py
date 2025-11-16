from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import PipelineConfig
from .pipeline import DocumentProcessor
from .schemas import DocumentResponse, HealthResponse
from .utils import guess_mimetype

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("doc-service")

app = FastAPI(title="Document Intelligence Service", version="0.1.0")
processor = DocumentProcessor(PipelineConfig.default())

# Раздача статических файлов
static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def root():
    """Главная страница с веб-интерфейсом"""
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "Document Intelligence Service", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/upload", response_model=DocumentResponse)
async def upload_document(file: Annotated[UploadFile, File(...)]) -> DocumentResponse:
    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    mimetype = guess_mimetype(file.filename or "upload", file.content_type)
    filename = file.filename or "document.pdf"
    LOGGER.info("Processing upload %s (%s)", filename, mimetype)

    try:
        response = processor.process(file_bytes, mimetype, filename)
        return response
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        error_msg = f"{type(exc).__name__}: {str(exc)}"
        LOGGER.exception("Failed to process document: %s", error_msg)
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500, 
            detail=f"Failed to process document: {error_msg}"
        ) from exc

