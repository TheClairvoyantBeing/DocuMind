"""CPU-only BGE reranking for bounded hybrid-search candidate sets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "onnx-community/bge-reranker-base-ONNX"
MODEL_REVISION = "f131ae72114cb18333648a2ee6b0942849e8ab95"
MODEL_FILE = "onnx/model_quantized.onnx"
MAX_CANDIDATES = 50


class CpuOnnxBgeReranker:
    """Score query/chunk pairs with the pinned INT8 BGE cross-encoder on CPU."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        max_length: int = 512,
        batch_size: int = 8,
    ) -> None:
        if max_length < 1:
            raise ValueError("max_length must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.cache_dir = cache_dir
        self.max_length = max_length
        self.batch_size = batch_size
        self._tokenizer: Any = None
        self._session: Any = None

    def load(self) -> None:
        """Load tokenizer and ONNX session without scoring a candidate."""
        self._load()

    def _load(self) -> None:
        if self._session is not None:
            return

        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        model_path = Path(
            snapshot_download(
                repo_id=MODEL_ID,
                revision=MODEL_REVISION,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
                allow_patterns=[
                    "config.json",
                    "onnx/model_quantized.onnx",
                    "special_tokens_map.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                ],
            )
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            str(model_path / MODEL_FILE),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        tokenizer_cls: Any = AutoTokenizer
        tokenizer = tokenizer_cls.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        self._session = session
        self._tokenizer = tokenizer

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return copied candidates ordered by descending cross-encoder score."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if len(candidates) > MAX_CANDIDATES:
            raise ValueError(f"candidates must not exceed {MAX_CANDIDATES}")
        if not candidates:
            return []

        documents: list[str] = []
        for index, candidate in enumerate(candidates):
            text = candidate.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"candidate {index} must contain non-empty text")
            documents.append(text)

        self._load()
        scores: list[float] = []
        input_names = {item.name for item in self._session.get_inputs()}
        for offset in range(0, len(documents), self.batch_size):
            batch = documents[offset : offset + self.batch_size]
            encoded = self._tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            model_inputs = {
                name: np.asarray(encoded[name], dtype=np.int64)
                for name in input_names
                if name in encoded
            }
            outputs = self._session.run(None, model_inputs)
            logits = np.asarray(outputs[0], dtype=np.float32)
            if logits.shape == (len(batch),):
                batch_scores = logits
            elif logits.shape == (len(batch), 1):
                batch_scores = logits[:, 0]
            elif logits.shape == (len(batch), 2):
                batch_scores = logits[:, 1] - logits[:, 0]
            else:
                raise ValueError(
                    "BGE reranker ONNX output had an unexpected shape: "
                    f"{logits.shape}"
                )
            if not np.isfinite(batch_scores).all():
                raise ValueError("BGE reranker returned non-finite scores")
            scores.extend(float(score) for score in batch_scores)

        ranked = [
            {**candidate, "rerank_score": score}
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        return sorted(ranked, key=lambda row: row["rerank_score"], reverse=True)
