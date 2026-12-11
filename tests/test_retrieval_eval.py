from __future__ import annotations

import sys

import numpy as np

from evals import retrieval_eval
from evals.retrieval_eval import DEFAULT_MANIFEST, run_retrieval_evaluation


class _FakeEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))


def test_synthetic_golden_retrieval_eval_uses_live_lancedb_search() -> None:
    metrics = run_retrieval_evaluation(DEFAULT_MANIFEST, embedder=_FakeEmbedder())

    assert metrics["answerable_cases"] == 24
    assert metrics["retrieval_recall_at_k"] == 1.0
    assert metrics["top_k"] == 8
    assert metrics["mean_reciprocal_rank_at_k"] > 0.0


def test_retrieval_eval_fails_when_mean_latency_exceeds_gate(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["retrieval_eval", "--max-mean-query-latency-ms", "100"],
    )
    monkeypatch.setattr(
        retrieval_eval,
        "run_retrieval_evaluation",
        lambda *_args, **_kwargs: {
            "retrieval_recall_at_k": 1.0,
            "mean_query_latency_ms": 101.0,
            "mean_reciprocal_rank_at_k": 1.0,
            "reranker_load_latency_ms": 0.0,
            "answerable_cases": 2,
            "top_k": 8,
        },
    )

    assert retrieval_eval.main() == 1
    assert "RETRIEVAL EVAL GATE FAILED" in capsys.readouterr().err
