from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from documind.indexing.pipeline import (
    delete_indexed_batch,
    delete_indexed_document,
    index_batch,
)
from documind.indexing.store import LanceChunkStore
from documind.ingestion.checkpoint import CheckpointStore
from documind.ingestion.parser import BoundingBox, ParsedBlock, ParsedPage


class _FakeEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))


def _create_parsed_batch(db_path) -> None:
    checkpoints = CheckpointStore(db_path)
    checkpoints.create_batch("batch-a", "synthetic", total_files=1)
    checkpoints.upsert_document(
        "doc-a",
        "batch-a",
        "synthetic.pdf",
        "sha256",
        123,
        status="indexed",
    )
    page = ParsedPage(
        page_number=1,
        parser_tier="tier1_docling",
        confidence=None,
        blocks=(
            ParsedBlock(
                "The synthetic invoice total is 123 dollars.",
                "table",
                BoundingBox(10.0, 20.0, 200.0, 80.0, "BOTTOMLEFT"),
            ),
        ),
    )
    checkpoints.upsert_page(
        "doc-a",
        1,
        status="parsed",
        parser_tier=page.parser_tier,
        content_json=page.to_json(),
    )


def test_index_batch_checkpoints_pages_and_delete_syncs_sqlite(tmp_path) -> None:
    sqlite_path = tmp_path / "checkpoints.sqlite3"
    lance_path = tmp_path / "index"
    _create_parsed_batch(sqlite_path)
    embedder = _FakeEmbedder()

    first = index_batch(
        "batch-a",
        sqlite_path,
        lance_path,
        embedder=embedder,
        vector_dimension=3,
    )
    assert (first.documents_seen, first.pages_indexed, first.chunks_indexed) == (1, 1, 1)

    store = LanceChunkStore(lance_path, vector_dimension=3)
    assert store.table.count_rows() == 1
    results = store.search(
        "invoice total",
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        batch_id="batch-a",
    )
    assert len(results) == 1
    assert results[0]["bbox"]["coordinate_origin"] == "BOTTOMLEFT"

    second = index_batch(
        "batch-a",
        sqlite_path,
        lance_path,
        embedder=embedder,
        vector_dimension=3,
    )
    assert (second.documents_seen, second.pages_indexed, second.chunks_indexed) == (
        0,
        0,
        0,
    )
    assert store.table.count_rows() == 1

    delete_indexed_batch("batch-a", sqlite_path, lance_path, vector_dimension=3)
    refreshed_store = LanceChunkStore(lance_path, vector_dimension=3)
    assert refreshed_store.table.count_rows() == 0
    with sqlite3.connect(sqlite_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM batches").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 0


def test_delete_document_removes_only_its_chunks_and_checkpoints(tmp_path) -> None:
    sqlite_path = tmp_path / "checkpoints.sqlite3"
    lance_path = tmp_path / "index"
    _create_parsed_batch(sqlite_path)
    checkpoints = CheckpointStore(sqlite_path)
    checkpoints.upsert_document(
        "doc-b",
        "batch-a",
        "synthetic-b.pdf",
        "sha256-b",
        456,
        status="indexed",
    )
    page = ParsedPage(
        page_number=1,
        parser_tier="tier0_native",
        confidence=1.0,
        blocks=(ParsedBlock("Separate source text.", "text", None),),
    )
    checkpoints.upsert_page(
        "doc-b",
        1,
        status="parsed",
        parser_tier=page.parser_tier,
        content_json=page.to_json(),
    )
    index_batch(
        "batch-a",
        sqlite_path,
        lance_path,
        embedder=_FakeEmbedder(),
        vector_dimension=3,
    )

    deleted_path = delete_indexed_document(
        "batch-a",
        "doc-a",
        sqlite_path,
        lance_path,
        vector_dimension=3,
    )

    assert deleted_path == "synthetic.pdf"
    store = LanceChunkStore(lance_path, vector_dimension=3)
    assert store.table.count_rows() == 1
    with sqlite3.connect(sqlite_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM documents WHERE doc_id = 'doc-a'"
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM pages WHERE doc_id = 'doc-a'"
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM documents WHERE doc_id = 'doc-b'"
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT total_files FROM batches WHERE batch_id = 'batch-a'"
        ).fetchone()[0] == 1


def test_invalid_persisted_page_is_not_checkpointed_as_indexed(tmp_path) -> None:
    sqlite_path = tmp_path / "checkpoints.sqlite3"
    _create_parsed_batch(sqlite_path)
    with sqlite3.connect(sqlite_path) as connection:
        connection.execute(
            "UPDATE pages SET content_json = ? WHERE doc_id = ? AND page_number = ?",
            ('{"page_number":9,"parser_tier":"tier0_native","blocks":[]}', "doc-a", 1),
        )

    with pytest.raises(ValueError, match="page number mismatch"):
        index_batch(
            "batch-a",
            sqlite_path,
            tmp_path / "index",
            embedder=_FakeEmbedder(),
            vector_dimension=3,
        )

    with sqlite3.connect(sqlite_path) as connection:
        status = connection.execute(
            "SELECT status FROM pages WHERE doc_id = ? AND page_number = ?",
            ("doc-a", 1),
        ).fetchone()[0]
    assert status == "parsed"
