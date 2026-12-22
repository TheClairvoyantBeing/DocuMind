"""Run grounded-answer quality checks against the synthetic Golden Set."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from documind.indexing.chunker import TextChunk
from documind.indexing.embeddings import BgeM3OnnxEmbedder
from documind.indexing.store import LanceChunkStore
from documind.rag.answerer import AnswerResult, GroundedAnswerer
from documind.rag.reranker import CpuOnnxBgeReranker
from documind.rag.retriever import HybridRetriever
from documind.rag.verifier import REFUSAL_TEXT, verify_citation_span

DEFAULT_MANIFEST = Path(__file__).parent / "golden_set" / "manifest.json"
EVAL_BATCH_ID = "answer-golden-eval"


@dataclass
class _AnswerEvalCounts:
    retrieval_hits: int = 0
    answerable_count: int = 0
    supported_answers: int = 0
    citation_count: int = 0
    exact_citations: int = 0
    valid_spans: int = 0
    unanswerable_count: int = 0
    unanswerable_refusals: int = 0
    unsupported_case_ids: list[str] = field(default_factory=list)
    citation_mismatch_case_ids: list[str] = field(default_factory=list)
    case_citation_ids: dict[str, list[str]] = field(default_factory=dict)

    def to_metrics(self) -> dict[str, Any]:
        ans = self.answerable_count
        cit = self.citation_count
        unans = self.unanswerable_count
        return {
            "retrieval_recall": self.retrieval_hits / ans if ans else 1.0,
            "supported_answer_rate": self.supported_answers / ans if ans else 1.0,
            "span_verification_rate": self.valid_spans / cit if cit else 1.0,
            "citation_precision": self.exact_citations / cit if cit else 1.0,
            "unanswerable_refusal_rate": self.unanswerable_refusals / unans if unans else 1.0,
            "answerable_cases": ans,
            "unanswerable_cases": unans,
            "unsupported_case_ids": self.unsupported_case_ids,
            "citation_mismatch_case_ids": self.citation_mismatch_case_ids,
            "answerable_case_citation_ids": self.case_citation_ids,
        }


def _load_golden_corpus(
    manifest_path: Path,
) -> tuple[dict[str, str], list[TextChunk], list[dict[str, Any]]]:
    data: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunk_texts: dict[str, str] = data["chunks"]
    chunk_sources: dict[str, dict[str, Any]] = data["chunk_sources"]
    cases: list[dict[str, Any]] = data["cases"]
    if set(chunk_texts) != set(chunk_sources):
        raise ValueError("Golden chunks and chunk source metadata must match")
    chunks: list[TextChunk] = []
    for chunk_id, text in chunk_texts.items():
        source = chunk_sources[chunk_id]
        page = source.get("page")
        if (
            not isinstance(source.get("doc_id"), str)
            or not isinstance(page, int)
            or isinstance(page, bool)
            or page < 1
        ):
            raise ValueError(f"Golden chunk {chunk_id} has invalid source metadata")
        chunks.append(
            TextChunk(
                chunk_id=chunk_id,
                doc_id=source["doc_id"],
                batch_id=EVAL_BATCH_ID,
                page_number=page,
                block_index=0,
                chunk_index=0,
                text=text,
                block_type="text",
                parser_tier="tier0_native",
                bbox=None,
            )
        )
    return chunk_texts, chunks, cases


def _record_case_result(
    counts: _AnswerEvalCounts,
    case: dict[str, Any],
    result: AnswerResult,
    chunk_texts: dict[str, str],
) -> None:
    if not case["answerable"]:
        counts.unanswerable_count += 1
        if result.answer == REFUSAL_TEXT and not result.citations:
            counts.unanswerable_refusals += 1
        return

    counts.answerable_count += 1
    expected = (case["expected_chunk_id"], case["expected_doc_id"], case["expected_page"])
    counts.case_citation_ids[case["id"]] = [c.chunk_id for c in result.citations]
    if expected[0] in result.retrieved_chunk_ids:
        counts.retrieval_hits += 1
    if any((c.chunk_id, c.doc_id, c.page) == expected for c in result.citations):
        counts.supported_answers += 1
    else:
        counts.unsupported_case_ids.append(case["id"])

    for citation in result.citations:
        counts.citation_count += 1
        if not verify_citation_span(citation, chunk_texts):
            continue
        counts.valid_spans += 1
        if (citation.chunk_id, citation.doc_id, citation.page) == expected:
            counts.exact_citations += 1
        else:
            counts.citation_mismatch_case_ids.append(case["id"])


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
    chunk_texts, chunks, cases = _load_golden_corpus(manifest_path)
    embedder = BgeM3OnnxEmbedder()
    vectors = np.asarray(embedder.encode([chunk.text for chunk in chunks]), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("Eval embedder returned an invalid corpus vector matrix")

    counts = _AnswerEvalCounts()
    with tempfile.TemporaryDirectory(prefix="documind-answer-eval-") as temp_dir:
        store = LanceChunkStore(Path(temp_dir) / "index", vector_dimension=int(vectors.shape[1]))
        store.upsert(chunks, vectors)
        store.ensure_text_index()
        reranker = CpuOnnxBgeReranker() if rerank else None
        if reranker is not None:
            reranker.load()
        answerer = GroundedAnswerer(
            HybridRetriever(store, embedder, reranker=reranker),
            evidence_limit=evidence_limit,
        )
        for case in cases:
            result = answerer.answer(
                case["question"],
                batch_id=EVAL_BATCH_ID,
                candidate_limit=candidate_limit,
            )
            _record_case_result(counts, case, result, chunk_texts)
    return counts.to_metrics()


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
