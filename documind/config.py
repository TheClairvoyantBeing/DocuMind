"""Hardware-safe default configuration for HP Victus 15 (Windows 11, 4 GB VRAM, 16 GB RAM)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HardwareConfig:
    # Windows spawn duplicates memory per worker; keep Docling CPU pool strictly <= 2
    max_cpu_workers: int = 2
    # Usable VRAM ceiling on RTX 3050 Ti 4 GB after Windows WDDM overhead
    vram_ceiling_gb: float = 3.2
    ram_ceiling_gb: float = 8.0
    # Model selections tuned for <= 3.2 GB single-model GPU residency
    tier2_vlm_model: str = "ibm-granite/granite-docling-258M"
    embedder_model: str = "Qwen/Qwen3-Embedding-0.6B"
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_device: str = "cpu"
    local_llm_model: str = "ollama/qwen2.5:3b"
    local_llm_context_tokens: int = 4096
    data_dir: Path = Path(".documind_data")
