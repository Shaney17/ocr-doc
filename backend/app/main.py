from __future__ import annotations

from pathlib import Path
import shutil
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from .config import get_settings
from .db import init_db
from .repository import add_document, create_batch, get_batch, get_document, list_batches
from .services.file_extractors import guess_mime_type
from .worker import process_batch


app = FastAPI(title="OCR HTML Workspace")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/api/health")
def health() -> dict:
    settings = get_settings()
    return {
        "ok": True,
        "model": settings.model,
        "runtime": settings.runtime,
        "base_url": settings.base_url,
        "mock": settings.mock_ocr,
    }


@app.get("/api/batches")
def api_list_batches() -> list[dict]:
    return list_batches()


@app.get("/api/batches/{batch_id}")
def api_get_batch(batch_id: int) -> dict:
    batch = get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")
    return batch


@app.post("/api/batches")
async def api_create_batch(
    background_tasks: BackgroundTasks,
    name: str = Form("Untitled OCR run"),
    files: list[UploadFile] = File(...),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one file")

    settings = get_settings()
    batch_id = create_batch(name.strip() or "Untitled OCR run", len(files))
    batch_dir = settings.upload_dir / f"batch_{batch_id}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    for upload in files:
        original_name = Path(upload.filename or "document").name
        target_path = batch_dir / f"{uuid4().hex}_{original_name}"
        with target_path.open("wb") as output:
            shutil.copyfileobj(upload.file, output)
        mime_type = upload.content_type or guess_mime_type(target_path)
        add_document(batch_id, original_name, mime_type, target_path)

    background_tasks.add_task(process_batch, batch_id)
    batch = get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=500, detail="Could not create batch")
    return batch


@app.get("/api/documents/{document_id}")
def api_get_document(document_id: int) -> dict:
    document = get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@app.get("/api/documents/{document_id}/download", response_class=PlainTextResponse)
def api_download_document(document_id: int) -> PlainTextResponse:
    document = get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    filename = Path(document["filename"]).stem + ".md"
    return PlainTextResponse(
        document["markdown"] or "",
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
