"""Background job state tracking and progress aggregation for DocuMind API."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)


class BatchJobManager:
    """Thread-safe in-memory tracker for active batch ingestion/indexing jobs."""

    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, object]] = {}
        self._lock = threading.Lock()

    def register(self, batch_id: str, total_files: int) -> None:
        now = time.monotonic()
        with self._lock:
            self._jobs[batch_id] = {
                "stage": "queued",
                "started_at": now,
                "phase_started_at": now,
                "total_files": total_files,
            }

    def update(self, batch_id: str, **values: object) -> None:
        with self._lock:
            job = self._jobs.get(batch_id)
            if job is not None:
                job.update(values)

    def set_stage(self, batch_id: str, stage: str) -> None:
        with self._lock:
            job = self._jobs.get(batch_id)
            if job is not None and job.get("stage") != stage:
                job["stage"] = stage
                job["phase_started_at"] = time.monotonic()

    def snapshot(self, batch_id: str) -> dict[str, object] | None:
        with self._lock:
            job = self._jobs.get(batch_id)
            return dict(job) if job is not None else None


def validate_persisted_sources(raw_sources: object) -> list[dict[str, object]]:
    """Validate persisted source metadata list from SQLite checkpoint."""
    if not isinstance(raw_sources, list):
        raise RuntimeError("Persisted batch sources have an invalid shape")
    sources: list[dict[str, object]] = []
    for value in raw_sources:
        if not isinstance(value, dict):
            raise RuntimeError("Persisted source metadata has an invalid shape")
        sources.append(value)
    return sources


def build_progress_payload(
    batch_id: str,
    job: dict[str, object] | None,
    persisted: dict[str, object] | None,
) -> dict[str, object]:
    """Build normalized progress response payload for a batch."""
    source_data = persisted or {
        "batch_id": batch_id,
        "status": "queued",
        "total_files": (
            job["total_files"]
            if job and isinstance(job.get("total_files"), int)
            else 0
        ),
        "sources": [],
    }
    sources = validate_persisted_sources(source_data.get("sources"))
    page_counts = _extract_page_counts(sources)
    pages_total = sum(counts[0] for counts in page_counts)
    pages_parsed = sum(counts[1] for counts in page_counts)
    pages_indexed = sum(counts[2] for counts in page_counts)
    files_completed = sum(
        source_status in {"indexed", "failed"}
        for _, _, _, source_status in page_counts
    )
    raw_files_total = source_data.get("total_files")
    files_total = raw_files_total if isinstance(raw_files_total, int) else 0
    page_counts_complete = len(sources) >= files_total and all(
        page_count > 0 or source_status == "failed"
        for page_count, _, _, source_status in page_counts
    )
    stage = _resolve_stage(job, source_data, pages_parsed, pages_indexed)
    elapsed = _compute_elapsed(job)
    progress = _compute_progress(
        stage, page_counts_complete, pages_total, pages_parsed, pages_indexed
    )
    eta_seconds = (
        round(elapsed * (100.0 - progress) / progress)
        if progress is not None and 0 < progress < 100 and elapsed > 0
        else None
    )
    return {
        "batch_id": batch_id,
        "status": stage,
        "stage": stage,
        "error": job.get("error") if job else None,
        "progress_percent": round(progress, 1) if progress is not None else None,
        "eta_seconds": eta_seconds,
        "eta_is_rough": True,
        "page_counts_complete": page_counts_complete,
        "pages_total": pages_total,
        "pages_parsed": pages_parsed,
        "pages_indexed": pages_indexed,
        "files_total": files_total,
        "files_completed": files_completed,
        "sources": sources,
    }


def _extract_page_counts(
    sources: list[dict[str, object]],
) -> list[tuple[int, int, int, str]]:
    page_counts: list[tuple[int, int, int, str]] = []
    for source in sources:
        page_count = source.get("page_count")
        parsed_count = source.get("pages_parsed")
        indexed_count = source.get("pages_indexed")
        source_status = source.get("status")
        if (
            not isinstance(page_count, int)
            or not isinstance(parsed_count, int)
            or not isinstance(indexed_count, int)
            or not isinstance(source_status, str)
        ):
            raise RuntimeError("Persisted source progress has invalid field types")
        page_counts.append((page_count, parsed_count, indexed_count, source_status))
    return page_counts


def _resolve_stage(
    job: dict[str, object] | None,
    source_data: dict[str, object],
    pages_parsed: int,
    pages_indexed: int,
) -> str:
    raw_stage = job.get("stage") if job else source_data.get("status")
    stage = raw_stage if isinstance(raw_stage, str) else "queued"
    if job is None:
        if stage == "running" or (
            stage in {"completed", "completed_with_errors"}
            and pages_parsed > pages_indexed
        ):
            return "interrupted"
        if stage == "completed_with_errors":
            return "completed"
    return stage


def _compute_elapsed(job: dict[str, object] | None) -> float:
    raw_started_at = job.get("started_at") if job else None
    started_at = (
        float(raw_started_at)
        if isinstance(raw_started_at, (int, float))
        else time.monotonic()
    )
    return max(0.0, time.monotonic() - started_at)


def _compute_progress(
    stage: str,
    page_counts_complete: bool,
    pages_total: int,
    pages_parsed: int,
    pages_indexed: int,
) -> float | None:
    if stage == "completed":
        return 100.0
    if page_counts_complete and pages_total:
        if stage == "indexing":
            return 50.0 + 50.0 * min(1.0, pages_indexed / pages_total)
        return 50.0 * min(1.0, pages_parsed / pages_total)
    return None


def run_batch_job(
    job_manager: BatchJobManager,
    batch_id: str,
    batch_dir: Path,
    checkpoint_path: Path,
    lance_path: Path,
    *,
    ingest_fn: Callable[..., object],
    index_fn: Callable[..., object],
    status_fn: Callable[..., object],
    store_cls: type,
) -> None:
    """Execute ingestion and indexing for an uploaded batch, recording stage transitions."""
    job_manager.set_stage(batch_id, "parsing")
    try:
        ingestion = ingest_fn(
            batch_dir,
            checkpoint_path,
            batch_id=batch_id,
            on_stage=lambda stage: job_manager.set_stage(batch_id, stage),
        )
        if ingestion.files_processed:
            job_manager.set_stage(batch_id, "indexing")
            indexing = index_fn(batch_id, checkpoint_path, lance_path)
            job_manager.update(
                batch_id,
                indexed_pages=indexing.pages_indexed,
                indexed_chunks=indexing.chunks_indexed,
            )
        job_manager.update(batch_id, stage="completed")
    except Exception as error:
        logger.exception("Background processing failed for batch %s", batch_id)
        if status_fn(batch_id, checkpoint_path) is not None:
            store_cls(checkpoint_path).set_batch_status(batch_id, "failed")
        job_manager.update(
            batch_id,
            stage="failed",
            error=f"{type(error).__name__}: {error}",
        )
