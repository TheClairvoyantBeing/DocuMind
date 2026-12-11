"""Batch-scoped dense and full-text hybrid retrieval."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from documind.indexing.store import LanceChunkStore

DEFAULT_CANDIDATES = 8
MAX_CANDIDATES = 50


class QueryEmbedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class CandidateReranker(Protocol):
    def load(self) -> None: ...

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]: ...


class HybridRetriever:
    """Generate CPU query embeddings and retrieve a bounded batch-scoped candidate set."""

    def __init__(
        self,
        store: LanceChunkStore,
        embedder: QueryEmbedder,
        reranker: CandidateReranker | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        *,
        batch_id: str,
        candidate_limit: int = DEFAULT_CANDIDATES,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if not batch_id.strip():
            raise ValueError("batch_id must not be empty")
        if not 1 <= candidate_limit <= MAX_CANDIDATES:
            raise ValueError(f"candidate_limit must be between 1 and {MAX_CANDIDATES}")

        query_vectors = np.asarray(self.embedder.encode([query]), dtype=np.float32)
        if query_vectors.shape != (1, self.store.vector_dimension):
            raise ValueError(
                "query embedder returned an unexpected shape: "
                f"{query_vectors.shape}; expected (1, {self.store.vector_dimension})"
            )
        candidates = self.store.search(
            query,
            query_vectors[0],
            limit=candidate_limit,
            batch_id=batch_id,
        )
        if self.reranker is not None:
            return self.reranker.rerank(query, candidates)
        return candidates
