"""Minimal Golden Eval runner for DocuMind ADLC merge gates.

Usage:
    python evals/run_eval.py --baseline
    python evals/run_eval.py --baseline --min-citation-precision 0.95 --min-refusal-rate 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from documind.rag.verifier import REFUSAL_TEXT, Citation, verify_citation_span  # noqa: E402

DEFAULT_MANIFEST = Path(__file__).parent / "golden_set" / "manifest.json"


@dataclass
class EvalPrediction:
    answer: str
    retrieved_chunk_ids: list[str]
    citations: list[Citation]


def baseline_predict(case: dict[str, Any]) -> EvalPrediction:
    """Deterministic Phase 0 baseline stub so the eval harness is testable before Phase 1."""
    if not case["answerable"]:
        return EvalPrediction(answer=REFUSAL_TEXT, retrieved_chunk_ids=[], citations=[])
    return EvalPrediction(
        answer=f"Grounded answer for {case['id']}",
        retrieved_chunk_ids=[case["expected_chunk_id"]],
        citations=[
            Citation(
                claim=case["question"],
                doc_id=case["expected_doc_id"],
                page=case["expected_page"],
                chunk_id=case["expected_chunk_id"],
                verbatim_quote=case["expected_quote"],
            )
        ],
    )


def run_evaluation(manifest_path: Path) -> dict[str, float]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunk_lookup: dict[str, str] = data["chunks"]
    cases: list[dict[str, Any]] = data["cases"]

    answerable_total = 0
    retrieval_hits = 0
    citations_total = 0
    citations_span_valid = 0
    citations_exact_match = 0
    unanswerable_total = 0
    unanswerable_refusals = 0

    for case in cases:
        pred = baseline_predict(case)

        if not case["answerable"]:
            unanswerable_total += 1
            if REFUSAL_TEXT.lower() in pred.answer.lower() and not pred.citations:
                unanswerable_refusals += 1
            continue

        answerable_total += 1
        if case["expected_chunk_id"] in pred.retrieved_chunk_ids:
            retrieval_hits += 1

        for cite in pred.citations:
            citations_total += 1
            span_ok = verify_citation_span(cite, chunk_lookup)
            if span_ok:
                citations_span_valid += 1
            if (
                span_ok
                and cite.doc_id == case["expected_doc_id"]
                and cite.page == case["expected_page"]
            ):
                citations_exact_match += 1

    return {
        "retrieval_recall": retrieval_hits / answerable_total if answerable_total else 1.0,
        "span_verification_rate": (
            citations_span_valid / citations_total if citations_total else 1.0
        ),
        "citation_precision": citations_exact_match / citations_total if citations_total else 1.0,
        "unanswerable_refusal_rate": (
            unanswerable_refusals / unanswerable_total if unanswerable_total else 1.0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DocuMind Golden Eval Suite.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--baseline", action="store_true", help="Run Phase 0 deterministic stub.")
    parser.add_argument("--min-citation-precision", type=float, default=0.95)
    parser.add_argument("--min-refusal-rate", type=float, default=1.0)
    parser.add_argument("--min-retrieval-recall", type=float, default=0.90)
    args = parser.parse_args()

    if not args.baseline:
        print("Phase 1-2 pipeline not wired yet. Re-run with --baseline for Phase 0 verification.")
        return 2

    metrics = run_evaluation(args.manifest)
    print(json.dumps(metrics, indent=2))

    failures = []
    if metrics["retrieval_recall"] < args.min_retrieval_recall:
        failures.append(
            f"retrieval_recall {metrics['retrieval_recall']:.2f} < {args.min_retrieval_recall}"
        )
    if metrics["citation_precision"] < args.min_citation_precision:
        failures.append(
            "citation_precision "
            f"{metrics['citation_precision']:.2f} < {args.min_citation_precision}"
        )
    if metrics["unanswerable_refusal_rate"] < args.min_refusal_rate:
        failures.append(
            "unanswerable_refusal_rate "
            f"{metrics['unanswerable_refusal_rate']:.2f} < {args.min_refusal_rate}"
        )

    if failures:
        print("EVAL GATE FAILED:", "; ".join(failures), file=sys.stderr)
        return 1

    print("EVAL GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
