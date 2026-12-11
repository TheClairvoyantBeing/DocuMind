"""Resumable page-by-page embedding and indexing from SQLite checkpoints."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from documind.indexing.chunker import chunk_pages
from documind.indexing.embeddings import EMBEDDING_DIMENSION, BgeM3OnnxEmbedder
from documind.indexing.store import LanceChunkStore
from documind.ingestion.parser import BoundingBox, ParsedBlock, ParsedPage


class TextEmbedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class IndexBatchResult:
    batch_id: str
    documents_seen: int
    pages_indexed: int
    chunks_indexed: int


def _parsed_page(content_json: str) -> ParsedPage:
    payload = json.loads(content_json)
    if not isinstance(payload, dict):
        raise ValueError("Persisted page content must be a JSON object")
    parser_tier = payload.get("parser_tier")
    if parser_tier not in {"tier0_native", "tier1_docling", "tier2_vlm"}:
        raise ValueError(f"Unknown parser tier in persisted page: {parser_tier!r}")

    raw_blocks = payload.get("blocks")
    if not isinstance(raw_blocks, list):
        raise ValueError("Persisted page content is missing its blocks")
    blocks: list[ParsedBlock] = []
    for raw_block in raw_blocks:
        if not isinstance(raw_block, dict):
            raise ValueError("Persisted page contains an invalid block")
        text = raw_block.get("text")
        label = raw_block.get("label")
        if not isinstance(text, str) or not isinstance(label, str):
            raise ValueError("Persisted page block is missing text or label")
        raw_bbox = raw_block.get("bbox")
        bbox = None
        if raw_bbox is not None:
            if not isinstance(raw_bbox, dict):
                raise ValueError("Persisted page block has an invalid bounding box")
            bbox = BoundingBox(
                left=float(raw_bbox["left"]),
                top=float(raw_bbox["top"]),
                right=float(raw_bbox["right"]),
                bottom=float(raw_bbox["bottom"]),
                coordinate_origin=_coordinate_origin(raw_bbox),
            )
        blocks.append(ParsedBlock(text=text, label=label, bbox=bbox))

    page_number = payload.get("page_number")
    confidence = payload.get("confidence")
    if not isinstance(page_number, int):
        raise ValueError("Persisted page number must be an integer")
    if confidence is not None and not isinstance(confidence, (int, float)):
        raise ValueError("Persisted page confidence must be numeric or null")
    return ParsedPage(
        page_number=page_number,
        parser_tier=parser_tier,
        confidence=float(confidence) if confidence is not None else None,
        blocks=tuple(blocks),
    )


def _coordinate_origin(bbox_data: dict[str, object]) -> str | None:
    origin = bbox_data.get("coordinate_origin")
    if origin is not None and not isinstance(origin, str):
        raise ValueError("Persisted bounding-box origin must be a string or null")
    return origin


def index_batch(
    batch_id: str,
    sqlite_path: str | Path,
    lance_path: str | Path,
    *,
    embedder: TextEmbedder | None = None,
    vector_dimension: int = EMBEDDING_DIMENSION,
) -> IndexBatchResult:
    """Index parsed pages independently; a page is checkpointed only after its upsert."""
    if not batch_id.strip():
        raise ValueError("batch_id must not be empty")
    if embedder is None:
        embedder = BgeM3OnnxEmbedder()

    connection = sqlite3.connect(sqlite_path)
    try:
        connection.row_factory = sqlite3.Row
        batch = connection.execute(
            "SELECT batch_id FROM batches WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
        if batch is None:
            raise ValueError(f"Batch not found: {batch_id}")

        documents = connection.execute(
            """
            SELECT doc_id FROM documents
            WHERE batch_id = ? AND status = 'indexed'
            ORDER BY doc_id
            """,
            (batch_id,),
        ).fetchall()
        store = LanceChunkStore(
            Path(lance_path),
            vector_dimension=vector_dimension,
        )
        pages_indexed = 0
        chunks_indexed = 0
        documents_seen = 0

        for document in documents:
            doc_id = str(document["doc_id"])
            page_numbers = connection.execute(
                """
                SELECT page_number FROM pages
                WHERE doc_id = ? AND status = 'parsed'
                ORDER BY page_number
                """,
                (doc_id,),
            ).fetchall()
            if page_numbers:
                documents_seen += 1

            for page_number_row in page_numbers:
                page_number = int(page_number_row["page_number"])
                content_row = connection.execute(
                    """
                    SELECT content_json FROM pages
                    WHERE doc_id = ? AND page_number = ? AND status = 'parsed'
                    """,
                    (doc_id, page_number),
                ).fetchone()
                if content_row is None or content_row["content_json"] is None:
                    raise ValueError(
                        f"Parsed page is missing content: {doc_id}, page {page_number}"
                    )

                page = _parsed_page(str(content_row["content_json"]))
                if page.page_number != page_number:
                    raise ValueError(
                        f"Persisted page number mismatch for {doc_id}: "
                        f"checkpoint={page_number}, content={page.page_number}"
                    )
                chunks = chunk_pages([page], doc_id=doc_id, batch_id=batch_id)
                if chunks:
                    vectors = embedder.encode([chunk.text for chunk in chunks])
                    store.upsert(chunks, vectors)
                    chunks_indexed += len(chunks)

                with connection:
                    connection.execute(
                        """
                        UPDATE pages SET status = 'indexed',
                            updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                        WHERE doc_id = ? AND page_number = ? AND status = 'parsed'
                        """,
                        (doc_id, page_number),
                    )
                pages_indexed += 1

        if store.table.count_rows():
            if pages_indexed or not store.has_index_for_column("text"):
                store.ensure_text_index()
            if store.table.count_rows() >= 256 and (
                pages_indexed or not store.has_index_for_column("vector")
            ):
                store.ensure_vector_index()
        return IndexBatchResult(
            batch_id=batch_id,
            documents_seen=documents_seen,
            pages_indexed=pages_indexed,
            chunks_indexed=chunks_indexed,
        )
    finally:
        connection.close()


def delete_indexed_batch(
    batch_id: str,
    sqlite_path: str | Path,
    lance_path: str | Path,
    *,
    vector_dimension: int = EMBEDDING_DIMENSION,
) -> None:
    """Remove a batch from LanceDB before cascading its SQLite checkpoints."""
    connection = sqlite3.connect(sqlite_path)
    try:
        exists = connection.execute(
            "SELECT 1 FROM batches WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
        if exists is None:
            raise ValueError(f"Batch not found: {batch_id}")
    finally:
        connection.close()

    store = LanceChunkStore(Path(lance_path), vector_dimension=vector_dimension)
    store.delete_batch(batch_id)

    connection = sqlite3.connect(sqlite_path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            connection.execute("DELETE FROM batches WHERE batch_id = ?", (batch_id,))
    finally:
        connection.close()


def delete_indexed_document(
    batch_id: str,
    doc_id: str,
    sqlite_path: str | Path,
    lance_path: str | Path,
    *,
    vector_dimension: int = EMBEDDING_DIMENSION,
) -> str:
    """Delete one notebook source from LanceDB and cascading SQLite data."""
    connection = sqlite3.connect(sqlite_path)
    try:
        row = connection.execute(
            """
            SELECT file_path FROM documents
            WHERE batch_id = ? AND doc_id = ?
            """,
            (batch_id, doc_id),
        ).fetchone()
        if row is None:
            raise ValueError(f"Document not found in batch {batch_id}: {doc_id}")
        file_path = str(row[0])
    finally:
        connection.close()

    LanceChunkStore(
        Path(lance_path),
        vector_dimension=vector_dimension,
    ).delete_document(batch_id, doc_id)

    connection = sqlite3.connect(sqlite_path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            connection.execute(
                "DELETE FROM documents WHERE batch_id = ? AND doc_id = ?",
                (batch_id, doc_id),
            )
            connection.execute(
                """
                UPDATE batches
                SET total_files = (
                    SELECT COUNT(*) FROM documents WHERE batch_id = ?
                ), updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE batch_id = ?
                """,
                (batch_id, batch_id),
            )
    finally:
        connection.close()
    return file_path
