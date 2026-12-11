from __future__ import annotations

import numpy as np

from documind.indexing.chunker import TextChunk
from documind.indexing.store import LanceChunkStore
from documind.ingestion.parser import BoundingBox


def _chunk(
    chunk_id: str = "chunk-1",
    *,
    text: str = "The annual revenue was 42 million dollars.",
    batch_id: str = "batch-1",
) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        doc_id="doc-1",
        batch_id=batch_id,
        page_number=2,
        block_index=1,
        chunk_index=0,
        text=text,
        block_type="table",
        parser_tier="tier1_docling",
        bbox=BoundingBox(10.0, 20.0, 200.0, 80.0, "BOTTOMLEFT"),
    )


def test_lance_store_upserts_searches_and_preserves_provenance(tmp_path) -> None:
    store = LanceChunkStore(tmp_path / "index", vector_dimension=3)
    chunk = _chunk()
    vector = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    assert store.upsert([chunk], vector) == 1
    store.ensure_text_index()
    results = store.search(
        "annual revenue",
        vector[0],
        batch_id="batch-1",
        limit=3,
    )

    assert len(results) == 1
    result = results[0]
    assert result["chunk_id"] == chunk.chunk_id
    assert result["page_number"] == 2
    assert result["block_type"] == "table"
    assert result["bbox"] == {
        "left": 10.0,
        "top": 20.0,
        "right": 200.0,
        "bottom": 80.0,
        "coordinate_origin": "BOTTOMLEFT",
    }
    assert "vector" not in result

    updated = _chunk(text="The annual revenue was 43 million dollars.")
    assert store.upsert([updated], vector) == 1
    assert store.table.count_rows() == 1
    store.delete_batch("batch-1")
    assert store.table.count_rows() == 0


def test_lance_store_validates_embedding_shapes(tmp_path) -> None:
    store = LanceChunkStore(tmp_path / "index", vector_dimension=3)
    chunk = _chunk()

    try:
        store.upsert([chunk], np.zeros((1, 2), dtype=np.float32))
    except ValueError as error:
        assert "Expected vectors" in str(error)
    else:
        raise AssertionError("invalid vector dimensions were accepted")


def test_lance_store_rejects_mismatched_existing_dimension(tmp_path) -> None:
    LanceChunkStore(tmp_path / "index", vector_dimension=3)

    try:
        LanceChunkStore(tmp_path / "index", vector_dimension=4)
    except ValueError as error:
        assert "does not match" in str(error)
    else:
        raise AssertionError("mismatched index dimensions were accepted")


def test_lance_store_builds_dense_index_for_large_corpus(tmp_path) -> None:
    store = LanceChunkStore(tmp_path / "index", vector_dimension=3)
    chunks = [
        _chunk(
            chunk_id=f"chunk-{index}",
            text=f"Synthetic indexed record {index}",
        )
        for index in range(256)
    ]
    vectors = np.zeros((256, 3), dtype=np.float32)
    vectors[:, 0] = 1.0
    vectors[:, 1] = np.arange(256, dtype=np.float32) / 256
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    store.upsert(chunks, vectors)
    store.ensure_vector_index()

    index_columns = [index.columns for index in store.table.list_indices()]
    assert ["vector"] in index_columns
