"""Phase 0 tests for hardware guardrails, checkpointing, citations, and evals."""

from __future__ import annotations

from pathlib import Path

from documind.config import HardwareConfig
from documind.ingestion.checkpoint import CheckpointStore
from documind.rag.verifier import Citation, verify_citation_span
from evals.run_eval import DEFAULT_MANIFEST, run_evaluation


def test_hardware_config_respects_victus_limits() -> None:
    cfg = HardwareConfig()
    assert cfg.max_cpu_workers <= 2
    assert cfg.vram_ceiling_gb <= 3.2
    assert cfg.ram_ceiling_gb <= 8.0
    assert cfg.reranker_device == "cpu"


def test_checkpoint_idempotent_resume_and_cascade_delete(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "documind.db")
    store.create_batch("batch_01", "/data/docs", total_files=2)
    store.upsert_document(
        "doc_1", "batch_01", "/data/docs/a.pdf", "hash_a", 1024, status="processing"
    )
    store.upsert_document("doc_2", "batch_01", "/data/docs/b.pdf", "hash_b", 2048, status="indexed")

    store.upsert_page("doc_1", 1, status="parsed", parser_tier="tier0_native", confidence=0.99)
    store.upsert_page(
        "doc_1", 2, status="failed", parser_tier="tier1_docling", error_message="timeout"
    )

    resumable = store.get_resumable_documents("batch_01")
    assert [d["doc_id"] for d in resumable] == ["doc_1"]

    pending_pages = store.get_pending_pages("doc_1")
    assert [p["page_number"] for p in pending_pages] == [2]

    store.delete_batch("batch_01")
    assert store.get_resumable_documents("batch_01") == []
    assert store.get_pending_pages("doc_1") == []


def test_citation_span_verifier() -> None:
    chunks = {"c1": "Payment terms are   Net 30 days from invoice receipt."}
    good = Citation("Net 30", "a.pdf", 1, "c1", "Net 30 days from invoice")
    bad = Citation("Net 60", "a.pdf", 1, "c1", "Net 60 days")

    assert verify_citation_span(good, chunks) is True
    assert verify_citation_span(bad, chunks) is False


def test_golden_eval_baseline_passes() -> None:
    metrics = run_evaluation(DEFAULT_MANIFEST)
    assert metrics["retrieval_recall"] == 1.0
    assert metrics["span_verification_rate"] == 1.0
    assert metrics["citation_precision"] == 1.0
    assert metrics["unanswerable_refusal_rate"] == 1.0


def test_golden_manifest_has_broader_multi_domain_cases() -> None:
    import json

    data = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    assert len(data["chunks"]) >= 30
    assert len(data["cases"]) >= 25
    assert sum(case["answerable"] for case in data["cases"]) >= 20
    assert sum(not case["answerable"] for case in data["cases"]) >= 5
    assert set(data["chunks"]) == set(data["chunk_sources"])
