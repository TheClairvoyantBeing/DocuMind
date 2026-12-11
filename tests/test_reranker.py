from __future__ import annotations

import numpy as np
import pytest

from documind.rag.reranker import MAX_CANDIDATES, CpuOnnxBgeReranker


class _FakeSession:
    def get_inputs(self):
        return [type("Input", (), {"name": "input_ids"})()]

    def run(self, _outputs, inputs):
        return [inputs["input_ids"][:, :1].astype(np.float32)]


class _FakeTokenizer:
    def __call__(self, _queries, documents, **_kwargs):
        return {
            "input_ids": np.array(
                [[len(document)] for document in documents],
                dtype=np.int64,
            )
        }


def test_reranker_sorts_by_score_and_preserves_candidate_metadata() -> None:
    reranker = CpuOnnxBgeReranker(batch_size=2)
    reranker._session = _FakeSession()
    reranker._tokenizer = _FakeTokenizer()
    candidates = [
        {"chunk_id": "short", "text": "a", "page_number": 2},
        {"chunk_id": "long", "text": "a longer evidence passage", "page_number": 3},
        {"chunk_id": "middle", "text": "medium", "page_number": 4},
    ]

    results = reranker.rerank("question", candidates)

    assert [row["chunk_id"] for row in results] == ["long", "middle", "short"]
    assert results[0]["page_number"] == 3
    assert results[0]["rerank_score"] == len("a longer evidence passage")
    assert "rerank_score" not in candidates[0]


@pytest.mark.parametrize(
    ("query", "candidates", "message"),
    [
        (" ", [{"text": "evidence"}], "query"),
        ("question", [{"text": " "}], "non-empty text"),
        ("question", [{"text": "evidence"}] * (MAX_CANDIDATES + 1), "exceed"),
    ],
)
def test_reranker_rejects_invalid_requests(query, candidates, message: str) -> None:
    reranker = CpuOnnxBgeReranker()

    with pytest.raises(ValueError, match=message):
        reranker.rerank(query, candidates)


def test_reranker_returns_empty_without_loading_model() -> None:
    reranker = CpuOnnxBgeReranker()

    assert reranker.rerank("question", []) == []
    assert reranker._session is None
