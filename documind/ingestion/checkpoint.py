"""Thin SQLite checkpoint store for resumable 100+ document batch ingestion."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


@dataclass(frozen=True)
class DocumentRecord:
    """Structured checkpoint fields for an ingested document."""

    doc_id: str
    batch_id: str
    file_path: str
    sha256: str
    file_size_bytes: int
    status: str = "queued"
    error_message: str | None = None


@dataclass(frozen=True)
class PageRecord:
    """Structured checkpoint fields for a single document page."""

    doc_id: str
    page_number: int
    status: str
    parser_tier: str | None = None
    confidence: float | None = None
    content_json: str | None = None
    error_message: str | None = None


class CheckpointStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)

    def create_batch(self, batch_id: str, source_dir: str, total_files: int = 0) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO batches (batch_id, source_dir, status, total_files)
                VALUES (?, ?, 'queued', ?)
                ON CONFLICT(batch_id) DO UPDATE SET
                    source_dir = excluded.source_dir,
                    total_files = excluded.total_files,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                """,
                (batch_id, source_dir, total_files),
            )

    def upsert_document_record(self, record: DocumentRecord) -> None:
        """Upsert a document checkpoint using a typed DocumentRecord."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, batch_id, file_path, sha256, file_size_bytes, status, error_message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id, sha256) DO UPDATE SET
                    file_path = excluded.file_path,
                    file_size_bytes = excluded.file_size_bytes,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                """,
                (
                    record.doc_id,
                    record.batch_id,
                    record.file_path,
                    record.sha256,
                    record.file_size_bytes,
                    record.status,
                    record.error_message,
                ),
            )

    def upsert_document(
        self,
        doc_id: str,
        batch_id: str,
        file_path: str,
        sha256: str,
        file_size_bytes: int,
        status: str = "queued",
        error_message: str | None = None,
    ) -> None:
        self.upsert_document_record(
            DocumentRecord(
                doc_id=doc_id,
                batch_id=batch_id,
                file_path=file_path,
                sha256=sha256,
                file_size_bytes=file_size_bytes,
                status=status,
                error_message=error_message,
            )
        )

    def get_document_by_hash(self, batch_id: str, sha256: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE batch_id = ? AND sha256 = ?",
                (batch_id, sha256),
            ).fetchone()
        return dict(row) if row is not None else None

    def set_document_page_count(self, doc_id: str, page_count: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET page_count = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE doc_id = ?
                """,
                (page_count, doc_id),
            )

    def set_document_status(
        self, doc_id: str, status: str, error_message: str | None = None
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = ?, error_message = ?,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE doc_id = ?
                """,
                (status, error_message, doc_id),
            )

    def upsert_page_record(self, record: PageRecord) -> None:
        """Upsert a page checkpoint using a typed PageRecord."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pages (
                    doc_id, page_number, parser_tier, confidence, status, content_json,
                    error_message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id, page_number) DO UPDATE SET
                    parser_tier = COALESCE(excluded.parser_tier, pages.parser_tier),
                    confidence = COALESCE(excluded.confidence, pages.confidence),
                    status = excluded.status,
                    content_json = COALESCE(excluded.content_json, pages.content_json),
                    error_message = excluded.error_message,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                """,
                (
                    record.doc_id,
                    record.page_number,
                    record.parser_tier,
                    record.confidence,
                    record.status,
                    record.content_json,
                    record.error_message,
                ),
            )

    def upsert_page(
        self,
        doc_id: str,
        page_number: int,
        status: str,
        parser_tier: str | None = None,
        confidence: float | None = None,
        content_json: str | None = None,
        error_message: str | None = None,
    ) -> None:
        self.upsert_page_record(
            PageRecord(
                doc_id=doc_id,
                page_number=page_number,
                status=status,
                parser_tier=parser_tier,
                confidence=confidence,
                content_json=content_json,
                error_message=error_message,
            )
        )

    def get_resumable_documents(self, batch_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE batch_id = ? AND status IN ('queued', 'processing')
                ORDER BY doc_id
                """,
                (batch_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_pending_pages(self, doc_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM pages
                WHERE doc_id = ? AND status IN ('pending', 'failed')
                ORDER BY page_number
                """,
                (doc_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_page_statuses(self, doc_id: str) -> dict[int, str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT page_number, status FROM pages WHERE doc_id = ?",
                (doc_id,),
            ).fetchall()
        return {int(row["page_number"]): str(row["status"]) for row in rows}

    def get_batch(self, batch_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def set_batch_status(self, batch_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE batches
                SET status = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE batch_id = ?
                """,
                (status, batch_id),
            )

    def delete_batch(self, batch_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM batches WHERE batch_id = ?", (batch_id,))
