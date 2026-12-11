"""Live retrieval evaluation against the synthetic Golden Set."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from documind.indexing.chunker import TextChunk  # noqa: E402
from documind.indexing.embeddings import BgeM3OnnxEmbedder  # noqa: E402
from documind.indexing.store import LanceChunkStore  # noqa: E402
from documind.rag.reranker import CpuOnnxBgeReranker  # noqa: E402
from documind.rag.retriever import CandidateReranker, HybridRetriever  # noqa: E402

DEFAULT_MANIFEST = Path(__file__).parent / "golden_set" / "manifest.json"
EVAL_BATCH_ID = "golden-eval"
DEFAULT_MAX_MEAN_QUERY_LATENCY_MS = 1500.0


class EvalEmbedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


def run_retrieval_evaluation(
    manifest_path: Path = DEFAULT_MANIFEST,
    *,
    embedder: EvalEmbedder | None = None,
    reranker: CandidateReranker | None = None,
    top_k: int = 8,
) -> dict[str, float | int]:
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50")
    if embedder is None:
        embedder = BgeM3OnnxEmbedder()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunk_texts: dict[str, str] = manifest["chunks"]
    cases = [case for case in manifest["cases"] if case["answerable"]]
    chunk_sources: dict[str, dict[str, object]] = manifest["chunk_sources"]
    if set(chunk_texts) != set(chunk_sources):
        raise ValueError("Golden chunks and chunk source metadata must match")

    source_by_chunk: dict[str, tuple[str, int]] = {}
    for chunk_id, source in chunk_sources.items():
        doc_id = source.get("doc_id")
        page = source.get("page")
        if not isinstance(doc_id, str) or not isinstance(page, int):
            raise ValueError(f"Golden chunk {chunk_id} has invalid source metadata")
        source_by_chunk[chunk_id] = (doc_id, page)

    for case in cases:
        expected_chunk_id = case["expected_chunk_id"]
        expected_source = source_by_chunk.get(expected_chunk_id)
        if expected_source != (case["expected_doc_id"], case["expected_page"]):
            raise ValueError(
                f"Golden case {case['id']} does not match its chunk source metadata"
            )

    chunks = [
        TextChunk(
            chunk_id=chunk_id,
            doc_id=source_by_chunk[chunk_id][0],
            batch_id=EVAL_BATCH_ID,
            page_number=source_by_chunk[chunk_id][1],
            block_index=0,
            chunk_index=0,
            text=text,
            block_type="text",
            parser_tier="tier0_native",
            bbox=None,
        )
        for chunk_id, text in chunk_texts.items()
    ]
    vectors = np.asarray(embedder.encode([chunk.text for chunk in chunks]), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("Eval embedder returned an invalid corpus vector matrix")

    reranker_load_seconds = 0.0
    if reranker is not None:
        load_started_at = perf_counter()
        reranker.load()
        reranker_load_seconds = perf_counter() - load_started_at

    with tempfile.TemporaryDirectory(prefix="documind-retrieval-eval-") as temp_dir:
        store = LanceChunkStore(
            Path(temp_dir) / "index",
            vector_dimension=int(vectors.shape[1]),
        )
        store.upsert(chunks, vectors)
        store.ensure_text_index()
        retriever = HybridRetriever(store, embedder, reranker=reranker)

        retrieval_hits = 0
        reciprocal_rank_total = 0.0
        latency_seconds = 0.0
        for case in cases:
            started_at = perf_counter()
            results = retriever.retrieve(
                case["question"],
                batch_id=EVAL_BATCH_ID,
                candidate_limit=top_k,
            )
            latency_seconds += perf_counter() - started_at
            for rank, row in enumerate(results, start=1):
                if row["chunk_id"] == case["expected_chunk_id"]:
                    retrieval_hits += 1
                    reciprocal_rank_total += 1 / rank
                    break

    answerable_count = len(cases)
    return {
        "retrieval_recall_at_k": (
            retrieval_hits / answerable_count if answerable_count else 1.0
        ),
        "mean_query_latency_ms": (
            latency_seconds * 1000 / answerable_count if answerable_count else 0.0
        ),
        "reranker_load_latency_ms": reranker_load_seconds * 1000,
        "mean_reciprocal_rank_at_k": (
            reciprocal_rank_total / answerable_count if answerable_count else 1.0
        ),
        "answerable_cases": answerable_count,
        "top_k": top_k,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate live DocuMind retrieval.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument(
        "--max-mean-query-latency-ms",
        type=float,
        default=DEFAULT_MAX_MEAN_QUERY_LATENCY_MS,
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="evaluate with the pinned CPU ONNX reranker",
    )
    args = parser.parse_args()

    if args.max_mean_query_latency_ms <= 0:
        parser.error("--max-mean-query-latency-ms must be positive")
    reranker = CpuOnnxBgeReranker() if args.rerank else None
    metrics = run_retrieval_evaluation(
        args.manifest,
        top_k=args.top_k,
        reranker=reranker,
    )
    print(json.dumps(metrics, indent=2))
    if (
        metrics["retrieval_recall_at_k"] < args.min_recall
        or metrics["mean_query_latency_ms"] > args.max_mean_query_latency_ms
    ):
        print("RETRIEVAL EVAL GATE FAILED", file=sys.stderr)
        return 1
    print("RETRIEVAL EVAL GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
