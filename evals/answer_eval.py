"""Run grounded-answer quality checks against the synthetic Golden Set."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from documind.indexing.chunker import TextChunk  # noqa: E402
from documind.indexing.embeddings import BgeM3OnnxEmbedder  # noqa: E402
from documind.indexing.store import LanceChunkStore  # noqa: E402
from documind.rag.answerer import GroundedAnswerer  # noqa: E402
from documind.rag.reranker import CpuOnnxBgeReranker  # noqa: E402
from documind.rag.retriever import HybridRetriever  # noqa: E402
from documind.rag.verifier import (  # noqa: E402
    REFUSAL_TEXT,
    verify_citation_span,
)

DEFAULT_MANIFEST = Path(__file__).parent / "golden_set" / "manifest.json"
EVAL_BATCH_ID = "answer-golden-eval"


def run_answer_evaluation(
    manifest_path: Path = DEFAULT_MANIFEST,
    *,
    candidate_limit: int = 8,
    evidence_limit: int = 1,
    rerank: bool = True,
) -> dict[str, Any]:
    if not 1 <= candidate_limit <= 50:
        raise ValueError("candidate_limit must be between 1 and 50")
    if not 1 <= evidence_limit <= candidate_limit:
        raise ValueError("evidence_limit must be between 1 and candidate_limit")
    data: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunk_texts: dict[str, str] = data["chunks"]
    chunk_sources: dict[str, dict[str, Any]] = data["chunk_sources"]
    cases: list[dict[str, Any]] = data["cases"]
    if set(chunk_texts) != set(chunk_sources):
        raise ValueError("Golden chunks and chunk source metadata must match")
    for chunk_id, source in chunk_sources.items():
        if (
            not isinstance(source.get("doc_id"), str)
            or not isinstance(source.get("page"), int)
            or isinstance(source.get("page"), bool)
            or source["page"] < 1
        ):
            raise ValueError(f"Golden chunk {chunk_id} has invalid source metadata")

    chunks = [
        TextChunk(
            chunk_id=chunk_id,
            doc_id=source["doc_id"],
            batch_id=EVAL_BATCH_ID,
            page_number=source["page"],
            block_index=0,
            chunk_index=0,
            text=text,
            block_type="text",
            parser_tier="tier0_native",
            bbox=None,
        )
        for chunk_id, text in chunk_texts.items()
        for source in [chunk_sources[chunk_id]]
    ]
    embedder = BgeM3OnnxEmbedder()
    vectors = np.asarray(embedder.encode([chunk.text for chunk in chunks]), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("Eval embedder returned an invalid corpus vector matrix")

    with tempfile.TemporaryDirectory(prefix="documind-answer-eval-") as temp_dir:
        store = LanceChunkStore(
            Path(temp_dir) / "index",
            vector_dimension=int(vectors.shape[1]),
        )
        store.upsert(chunks, vectors)
        store.ensure_text_index()
        reranker = CpuOnnxBgeReranker() if rerank else None
        if reranker is not None:
            reranker.load()
        answerer = GroundedAnswerer(
            HybridRetriever(store, embedder, reranker=reranker),
            evidence_limit=evidence_limit,
        )

        retrieval_hits = 0
        answerable_count = 0
        supported_answers = 0
        citation_count = 0
        exact_citations = 0
        valid_spans = 0
        unanswerable_count = 0
        unanswerable_refusals = 0
        unsupported_case_ids: list[str] = []
        citation_mismatch_case_ids: list[str] = []
        case_citation_ids: dict[str, list[str]] = {}
        for case in cases:
            result = answerer.answer(
                case["question"],
                batch_id=EVAL_BATCH_ID,
                candidate_limit=candidate_limit,
            )
            if not case["answerable"]:
                unanswerable_count += 1
                if result.answer == REFUSAL_TEXT and not result.citations:
                    unanswerable_refusals += 1
                continue

            answerable_count += 1
            expected_chunk_id = case["expected_chunk_id"]
            case_citation_ids[case["id"]] = [
                citation.chunk_id for citation in result.citations
            ]
            if expected_chunk_id in result.retrieved_chunk_ids:
                retrieval_hits += 1
            if any(
                citation.chunk_id == expected_chunk_id
                and citation.doc_id == case["expected_doc_id"]
                and citation.page == case["expected_page"]
                for citation in result.citations
            ):
                supported_answers += 1
            else:
                unsupported_case_ids.append(case["id"])

            for citation in result.citations:
                citation_count += 1
                if verify_citation_span(citation, chunk_texts):
                    valid_spans += 1
                    if (
                        citation.chunk_id == expected_chunk_id
                        and citation.doc_id == case["expected_doc_id"]
                        and citation.page == case["expected_page"]
                    ):
                        exact_citations += 1
                    else:
                        citation_mismatch_case_ids.append(case["id"])

    return {
        "retrieval_recall": retrieval_hits / answerable_count if answerable_count else 1.0,
        "supported_answer_rate": (
            supported_answers / answerable_count if answerable_count else 1.0
        ),
        "span_verification_rate": valid_spans / citation_count if citation_count else 1.0,
        "citation_precision": exact_citations / citation_count if citation_count else 1.0,
        "unanswerable_refusal_rate": (
            unanswerable_refusals / unanswerable_count if unanswerable_count else 1.0
        ),
        "answerable_cases": answerable_count,
        "unanswerable_cases": unanswerable_count,
        "unsupported_case_ids": unsupported_case_ids,
        "citation_mismatch_case_ids": citation_mismatch_case_ids,
        "answerable_case_citation_ids": case_citation_ids,
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate locally grounded answers.")
    parser.add_argument("--candidate-limit", type=int, default=8)
    parser.add_argument("--evidence-limit", type=int, default=1)
    parser.add_argument(
        "--no-rerank",
        dest="rerank",
        action="store_false",
        default=True,
        help="Skip the default CPU ONNX evidence reranker.",
    )
    args = parser.parse_args()
    metrics = run_answer_evaluation(
        candidate_limit=args.candidate_limit,
        evidence_limit=args.evidence_limit,
        rerank=args.rerank,
    )
    print(json.dumps(metrics, indent=2))
    passed = (
        metrics["retrieval_recall"] >= 0.90
        and metrics["supported_answer_rate"] >= 0.95
        and metrics["span_verification_rate"] == 1.0
        and metrics["citation_precision"] >= 0.95
        and metrics["unanswerable_refusal_rate"] == 1.0
    )
    print("GROUNDED ANSWER EVAL GATE PASSED" if passed else "GROUNDED ANSWER EVAL GATE FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
