"""Shared local query construction for the CLI and browser API."""

from __future__ import annotations

from pathlib import Path

from documind.indexing.embeddings import BgeM3OnnxEmbedder
from documind.indexing.store import LanceChunkStore
from documind.rag.answerer import AnswerResult, GroundedAnswerer
from documind.rag.reranker import CpuOnnxBgeReranker
from documind.rag.retriever import HybridRetriever


def build_answerer(
    index_path: str | Path,
    *,
    rerank: bool = True,
) -> GroundedAnswerer:
    embedder = BgeM3OnnxEmbedder()
    store = LanceChunkStore(Path(index_path))
    reranker = CpuOnnxBgeReranker() if rerank else None
    return GroundedAnswerer(
        HybridRetriever(store, embedder, reranker=reranker)
    )


def answer_batch_query(
    question: str,
    batch_id: str,
    index_path: str | Path,
    *,
    candidate_limit: int = 8,
    rerank: bool = True,
    answerer: GroundedAnswerer | None = None,
) -> AnswerResult:
    if answerer is None:
        answerer = build_answerer(index_path, rerank=rerank)
    return answerer.answer(
        question,
        batch_id=batch_id,
        candidate_limit=candidate_limit,
    )
