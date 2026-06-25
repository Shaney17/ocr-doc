from __future__ import annotations

from pathlib import Path

from .repository import (
    get_documents_for_batch,
    refresh_batch_counts,
    update_batch_status,
    update_document_status,
)
from .services.unlimited_ocr import UnlimitedOCRClient


def process_batch(batch_id: int) -> None:
    update_batch_status(batch_id, "processing")
    client = UnlimitedOCRClient()
    for document in get_documents_for_batch(batch_id):
        document_id = int(document["id"])
        update_document_status(document_id, "processing")
        refresh_batch_counts(batch_id)
        try:
            markdown = client.document_to_markdown(Path(document["file_path"]), document_id)
            update_document_status(document_id, "completed", markdown=markdown)
        except Exception as exc:
            update_document_status(document_id, "failed", error=str(exc))
        refresh_batch_counts(batch_id)
