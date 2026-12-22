"""CPU-only BGE-M3 embeddings through its ONNX export."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "gpahal/bge-m3-onnx-int8"
MODEL_REVISION = "2b34e84df040034d4b9eabb62383a87c18955822"
EMBEDDING_DIMENSION = 1024


class BgeM3OnnxEmbedder:
    """Load BGE-M3's ONNX artifact lazily and keep inference on the CPU."""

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
                    "model_quantized.onnx",
                    "config.json",
                    "ort_config.json",
                    "special_tokens_map.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "sentencepiece.bpe.model",
                ],
            )
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            str(model_path / "model_quantized.onnx"),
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

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized dense embeddings as float32 CPU arrays."""
        if not texts:
            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
        self._load()

        embeddings: list[np.ndarray] = []
        input_names = {item.name for item in self._session.get_inputs()}
        for offset in range(0, len(texts), self.batch_size):
            batch = texts[offset : offset + self.batch_size]
            encoded = self._tokenizer(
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
            batch_embeddings = np.asarray(outputs[0], dtype=np.float32)
            if batch_embeddings.shape != (len(batch), EMBEDDING_DIMENSION):
                raise ValueError(
                    "BGE-M3 ONNX output had an unexpected shape: "
                    f"{batch_embeddings.shape}"
                )
            norms = np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
            embeddings.append(batch_embeddings / np.maximum(norms, 1e-12))

        result = np.concatenate(embeddings, axis=0).astype(np.float32, copy=False)
        if result.shape != (len(texts), EMBEDDING_DIMENSION):
            raise ValueError(
                "BGE-M3 returned an unexpected embedding shape: "
                f"{result.shape}; expected ({len(texts)}, {EMBEDDING_DIMENSION})"
            )
        return result
