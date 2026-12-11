from __future__ import annotations

import numpy as np
import pytest

from documind.indexing.embeddings import EMBEDDING_DIMENSION, BgeM3OnnxEmbedder


class _FakeSession:
    def get_inputs(self):
        return [type("Input", (), {"name": "input_ids"})()]

    def run(self, _outputs, inputs):
        vectors = np.zeros((len(inputs["input_ids"]), EMBEDDING_DIMENSION), dtype=np.float32)
        vectors[:, 0] = 3.0
        vectors[:, 1] = 4.0
        return [vectors]


class _FakeTokenizer:
    def __call__(self, texts, **_kwargs):
        return {"input_ids": np.ones((len(texts), 2), dtype=np.int64)}


def test_empty_input_does_not_load_or_download_model() -> None:
    embedder = BgeM3OnnxEmbedder()

    vectors = embedder.encode([])

    assert vectors.shape == (0, EMBEDDING_DIMENSION)
    assert vectors.dtype == np.float32
    assert embedder._session is None


def test_embeddings_are_batched_and_normalized() -> None:
    embedder = BgeM3OnnxEmbedder(batch_size=2)
    embedder._session = _FakeSession()
    embedder._tokenizer = _FakeTokenizer()

    vectors = embedder.encode(["first", "second", "third"])

    assert vectors.shape == (3, EMBEDDING_DIMENSION)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[:, :2], np.array([[0.6, 0.8]] * 3))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_length": 0}, "max_length"),
        ({"batch_size": 0}, "batch_size"),
    ],
)
def test_embedder_rejects_invalid_limits(kwargs, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        BgeM3OnnxEmbedder(**kwargs)
