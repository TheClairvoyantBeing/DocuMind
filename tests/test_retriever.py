from __future__ import annotations

import numpy as np
import pytest

from documind.indexing.chunker import TextChunk
from documind.indexing.store import LanceChunkStore
from documind.rag.retriever import HybridRetriever


class _FakeEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))


class _FakeReranker:
    def load(self) -> None:
        pass

    def rerank(self, query, candidates):
        assert query == "What is the quarterly target?"
        return list(reversed(candidates))


def _chunk(chunk_id: str, batch_id: str, text: str) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{batch_id}",
        batch_id=batch_id,
        page_number=1,
        block_index=0,
        chunk_index=0,
        text=text,
        block_type="paragraph",
        parser_tier="tier0_native",
        bbox=None,
    )


def test_hybrid_retriever_returns_candidates_only_from_requested_batch(tmp_path) -> None:
    store = LanceChunkStore(tmp_path / "index", vector_dimension=3)
    chunks = [
        _chunk("chunk-a", "batch-a", "Quarterly target is 120 units."),
        _chunk("chunk-b", "batch-b", "Quarterly target is 240 units."),
    ]
    vectors = np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32)
    store.upsert(chunks, vectors)
    store.ensure_text_index()

    retriever = HybridRetriever(store, _FakeEmbedder())
    results = retriever.retrieve(
        "What is the quarterly target?",
        batch_id="batch-a",
        candidate_limit=5,
    )

    assert [row["chunk_id"] for row in results] == ["chunk-a"]
    assert results[0]["batch_id"] == "batch-a"


def test_hybrid_retriever_applies_optional_reranker(tmp_path) -> None:
    store = LanceChunkStore(tmp_path / "index", vector_dimension=3)
    chunks = [
        _chunk("chunk-a", "batch-a", "Quarterly target is 120 units."),
        _chunk("chunk-b", "batch-a", "Quarterly target is 240 units."),
    ]
    store.upsert(chunks, np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32))
    store.ensure_text_index()
    query = "What is the quarterly target?"
    baseline = HybridRetriever(store, _FakeEmbedder()).retrieve(
        query,
        batch_id="batch-a",
        candidate_limit=2,
    )
    retriever = HybridRetriever(store, _FakeEmbedder(), reranker=_FakeReranker())

    results = retriever.retrieve(
        query,
        batch_id="batch-a",
        candidate_limit=2,
    )

    assert [row["chunk_id"] for row in results] == [
        row["chunk_id"] for row in reversed(baseline)
    ]


@pytest.mark.parametrize(
    ("query", "batch_id", "candidate_limit", "message"),
    [
        (" ", "batch-a", 5, "query"),
        ("query", " ", 5, "batch_id"),
        ("query", "batch-a", 0, "candidate_limit"),
        ("query", "batch-a", 51, "candidate_limit"),
    ],
)
def test_hybrid_retriever_rejects_invalid_requests(
    tmp_path,
    query: str,
    batch_id: str,
    candidate_limit: int,
    message: str,
) -> None:
    store = LanceChunkStore(tmp_path / "index", vector_dimension=3)
    retriever = HybridRetriever(store, _FakeEmbedder())

    with pytest.raises(ValueError, match=message):
        retriever.retrieve(
            query,
            batch_id=batch_id,
            candidate_limit=candidate_limit,
        )


def test_hybrid_retriever_rejects_wrong_embedding_shape(tmp_path) -> None:
    store = LanceChunkStore(tmp_path / "index", vector_dimension=3)
    retriever = HybridRetriever(store, _WrongShapeEmbedder())

    with pytest.raises(ValueError, match="unexpected shape"):
        retriever.retrieve("query", batch_id="batch-a")


class _WrongShapeEmbedder:
    def encode(self, _texts: list[str]) -> np.ndarray:
        return np.zeros((1, 2), dtype=np.float32)
