from __future__ import annotations

from pathlib import Path
import sqlite3

from .db import db, row_to_dict, utc_now


def create_batch(name: str, total: int) -> int:
    now = utc_now()
    with db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO batches (name, status, total, completed, failed, created_at, updated_at)
            VALUES (?, 'queued', ?, 0, 0, ?, ?)
            """,
            (name, total, now, now),
        )
        return int(cursor.lastrowid)


def add_document(batch_id: int, filename: str, mime_type: str, file_path: Path) -> int:
    now = utc_now()
    with db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO documents
                (batch_id, filename, mime_type, file_path, status, markdown, error, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'queued', '', NULL, ?, ?)
            """,
            (batch_id, filename, mime_type, str(file_path), now, now),
        )
        return int(cursor.lastrowid)


def list_batches() -> list[dict]:
    with db() as conn:
        rows = conn.execute(
            """
            SELECT b.*, COALESCE(d.document_count, 0) AS document_count
            FROM batches b
            LEFT JOIN (
                SELECT batch_id, COUNT(*) AS document_count
                FROM documents
                GROUP BY batch_id
            ) d ON d.batch_id = b.id
            ORDER BY b.created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_batch(batch_id: int) -> dict | None:
    with db() as conn:
        batch = row_to_dict(conn.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone())
        if not batch:
            return None
        docs = conn.execute(
            "SELECT * FROM documents WHERE batch_id = ? ORDER BY id ASC",
            (batch_id,),
        ).fetchall()
    batch["documents"] = [dict(row) for row in docs]
    return batch


def get_document(document_id: int) -> dict | None:
    with db() as conn:
        return row_to_dict(conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone())


def get_documents_for_batch(batch_id: int) -> list[dict]:
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE batch_id = ? ORDER BY id ASC",
            (batch_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def update_batch_status(batch_id: int, status: str) -> None:
    with db() as conn:
        conn.execute(
            "UPDATE batches SET status = ?, updated_at = ? WHERE id = ?",
            (status, utc_now(), batch_id),
        )


def update_document_status(document_id: int, status: str, markdown: str = "", error: str | None = None) -> None:
    with db() as conn:
        conn.execute(
            """
            UPDATE documents
            SET status = ?, markdown = ?, error = ?, updated_at = ?
            WHERE id = ?
            """,
            (status, markdown, error, utc_now(), document_id),
        )


def refresh_batch_counts(batch_id: int) -> None:
    with db() as conn:
        counts = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                SUM(CASE WHEN status IN ('queued', 'processing') THEN 1 ELSE 0 END) AS pending
            FROM documents
            WHERE batch_id = ?
            """,
            (batch_id,),
        ).fetchone()
        total = int(counts["total"] or 0)
        completed = int(counts["completed"] or 0)
        failed = int(counts["failed"] or 0)
        pending = int(counts["pending"] or 0)
        if pending:
            status = "processing"
        elif failed and completed:
            status = "partial"
        elif failed:
            status = "failed"
        else:
            status = "completed"

        conn.execute(
            """
            UPDATE batches
            SET total = ?, completed = ?, failed = ?, status = ?, updated_at = ?
            WHERE id = ?
            """,
            (total, completed, failed, status, utc_now(), batch_id),
        )

