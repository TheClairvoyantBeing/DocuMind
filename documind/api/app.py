"""Loopback-only local upload and grounded chat API."""

from __future__ import annotations

import logging
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from documind.indexing.pipeline import delete_indexed_document, index_batch
from documind.ingestion.batch import (
    get_batch_progress,
    get_batch_status,
    ingest_directory,
)
from documind.ingestion.checkpoint import CheckpointStore
from documind.rag.service import answer_batch_query

logger = logging.getLogger(__name__)
MAX_FILES_PER_UPLOAD = 10
MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024
MAX_TOTAL_SIZE_BYTES = 500 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx"}
COPY_CHUNK_SIZE = 1024 * 1024


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    candidate_limit: int = Field(default=8, ge=1, le=50)
    rerank: bool = True


def create_app(
    db_path: str | Path = Path(".documind_data") / "documind.sqlite3",
    index_path: str | Path = Path(".documind_data") / "lancedb",
    uploads_dir: str | Path = Path(".documind_data") / "uploads",
) -> FastAPI:
    checkpoint_path = Path(db_path)
    lance_path = Path(index_path)
    upload_root = Path(uploads_dir)
    app = FastAPI(title="DocuMind Local Chat", docs_url=None, redoc_url=None)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="documind-ingest")
    jobs: dict[str, dict[str, object]] = {}
    jobs_lock = threading.Lock()

    def update_job(batch_id: str, **values: object) -> None:
        with jobs_lock:
            job = jobs.get(batch_id)
            if job is not None:
                job.update(values)

    def set_job_stage(batch_id: str, stage: str) -> None:
        with jobs_lock:
            job = jobs.get(batch_id)
            if job is not None and job.get("stage") != stage:
                job["stage"] = stage
                job["phase_started_at"] = time.monotonic()

    def process_batch(batch_id: str, batch_dir: Path) -> None:
        set_job_stage(batch_id, "parsing")
        try:
            ingestion = ingest_directory(
                batch_dir,
                checkpoint_path,
                batch_id=batch_id,
                on_stage=lambda stage: set_job_stage(batch_id, stage),
            )
            if ingestion.files_processed:
                set_job_stage(batch_id, "indexing")
                indexing = index_batch(batch_id, checkpoint_path, lance_path)
                update_job(
                    batch_id,
                    indexed_pages=indexing.pages_indexed,
                    indexed_chunks=indexing.chunks_indexed,
                )
            update_job(batch_id, stage="completed")
        except Exception as error:
            logger.exception("Background processing failed for batch %s", batch_id)
            if get_batch_status(batch_id, checkpoint_path) is not None:
                CheckpointStore(checkpoint_path).set_batch_status(batch_id, "failed")
            update_job(
                batch_id,
                stage="failed",
                error=f"{type(error).__name__}: {error}",
            )

    def job_snapshot(batch_id: str) -> dict[str, object] | None:
        with jobs_lock:
            job = jobs.get(batch_id)
            return dict(job) if job is not None else None

    @app.middleware("http")
    async def reject_cross_origin_mutations(request: Request, call_next):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            expected_origin = str(request.base_url).rstrip("/")
            if origin is not None and origin.rstrip("/") != expected_origin:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-origin requests are not allowed."},
                )
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return _INDEX_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/batches")
    def upload_documents(
        files: Annotated[list[UploadFile], File(description="PDF or DOCX files")],
    ) -> JSONResponse:
        if not files:
            raise HTTPException(status_code=400, detail="Choose at least one PDF or DOCX file.")
        if len(files) > MAX_FILES_PER_UPLOAD:
            raise HTTPException(
                status_code=413,
                detail=f"Upload no more than {MAX_FILES_PER_UPLOAD} files at once.",
            )
        for upload in files:
            extension = Path(upload.filename or "").suffix.lower()
            if extension not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=415,
                    detail="Only PDF and DOCX uploads are supported.",
                )

        batch_id = f"batch_{uuid.uuid4().hex}"
        batch_dir = upload_root / batch_id
        batch_dir.mkdir(parents=True, exist_ok=False)
        total_size = 0
        try:
            for index, upload in enumerate(files, start=1):
                extension = Path(upload.filename or "").suffix.lower()
                destination = batch_dir / f"upload_{index:02d}{extension}"
                file_size = 0
                with destination.open("wb") as target:
                    while chunk := upload.file.read(COPY_CHUNK_SIZE):
                        file_size += len(chunk)
                        total_size += len(chunk)
                        if file_size > MAX_FILE_SIZE_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail="A file exceeds the 100 MiB upload limit.",
                            )
                        if total_size > MAX_TOTAL_SIZE_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail="The upload exceeds the 500 MiB batch limit.",
                            )
                        target.write(chunk)
        except HTTPException:
            shutil.rmtree(batch_dir)
            raise

        try:
            CheckpointStore(checkpoint_path).create_batch(
                batch_id,
                str(batch_dir),
                total_files=len(files),
            )
        except Exception:
            shutil.rmtree(batch_dir)
            logger.exception("Could not initialize uploaded batch %s", batch_id)
            raise
        now = time.monotonic()
        with jobs_lock:
            jobs[batch_id] = {
                "stage": "queued",
                "started_at": now,
                "phase_started_at": now,
                "total_files": len(files),
            }
        executor.submit(process_batch, batch_id, batch_dir)
        return JSONResponse(
            status_code=202,
            content={"batch_id": batch_id, "status": "queued"},
        )

    @app.get("/api/batches/{batch_id}/progress")
    def batch_progress(batch_id: str) -> dict[str, object]:
        job = job_snapshot(batch_id)
        persisted = get_batch_progress(batch_id, checkpoint_path)
        if job is None and persisted is None:
            raise HTTPException(status_code=404, detail="Batch not found.")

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
        source_values = source_data.get("sources")
        if not isinstance(source_values, list):
            raise RuntimeError("Persisted batch sources have an invalid shape")
        sources: list[dict[str, object]] = []
        for value in source_values:
            if not isinstance(value, dict):
                raise RuntimeError("Persisted source metadata has an invalid shape")
            sources.append(value)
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
            page_counts.append(
                (page_count, parsed_count, indexed_count, source_status)
            )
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
        raw_stage = job.get("stage") if job else source_data.get("status")
        stage = raw_stage if isinstance(raw_stage, str) else "queued"
        if job is None:
            if stage == "running" or (
                stage in {"completed", "completed_with_errors"}
                and pages_parsed > pages_indexed
            ):
                stage = "interrupted"
            elif stage == "completed_with_errors":
                stage = "completed"
        raw_started_at = job.get("started_at") if job else None
        started_at = (
            float(raw_started_at)
            if isinstance(raw_started_at, (int, float))
            else time.monotonic()
        )
        elapsed = max(0.0, time.monotonic() - started_at)

        progress: float | None = None
        if stage == "completed":
            progress = 100.0
        elif page_counts_complete and pages_total:
            # Reserve half the estimate for parsing and half for indexing.
            if stage == "indexing":
                progress = 50.0 + 50.0 * min(1.0, pages_indexed / pages_total)
            else:
                progress = 50.0 * min(1.0, pages_parsed / pages_total)
        eta_seconds: int | None = None
        if progress is not None and 0 < progress < 100 and elapsed > 0:
            eta_seconds = round(elapsed * (100.0 - progress) / progress)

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

    @app.delete("/api/batches/{batch_id}/sources/{doc_id}")
    def remove_source(batch_id: str, doc_id: str) -> dict[str, object]:
        job = job_snapshot(batch_id)
        if job is not None and job["stage"] not in {"completed", "failed"}:
            raise HTTPException(
                status_code=409,
                detail="Wait for notebook processing to finish before removing a source.",
            )
        progress = get_batch_progress(batch_id, checkpoint_path)
        if progress is None:
            raise HTTPException(status_code=404, detail="Batch not found.")
        if progress["status"] == "running" and job is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Notebook processing is active or interrupted; "
                    "resume it before removing a source."
                ),
            )
        source_values = progress.get("sources")
        if not isinstance(source_values, list):
            raise RuntimeError("Persisted batch sources have an invalid shape")
        source_records = [
            item for item in source_values if isinstance(item, dict)
        ]
        source = next(
            (
                item
                for item in source_records
                if item.get("doc_id") == doc_id
            ),
            None,
        )
        if source is None:
            raise HTTPException(status_code=404, detail="Source not found in this batch.")

        try:
            # Remove notebook state and index rows, but retain the uploaded file.
            delete_indexed_document(
                batch_id,
                doc_id,
                checkpoint_path,
                lance_path,
            )
        except ValueError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return {
            "batch_id": batch_id,
            "doc_id": doc_id,
            "deleted": True,
            "original_file_retained": True,
        }

    @app.post("/api/batches/{batch_id}/chat")
    def chat(batch_id: str, request: ChatRequest) -> dict[str, object]:
        batch_status = get_batch_status(batch_id, checkpoint_path)
        if batch_status is None:
            raise HTTPException(status_code=404, detail="Batch not found.")
        job = job_snapshot(batch_id)
        if (
            batch_status.get("status") in {"queued", "running"}
            or job is not None
            and job["stage"] not in {"completed", "failed"}
        ):
            raise HTTPException(
                status_code=409,
                detail="Wait until notebook processing is complete before asking questions.",
            )
        result = answer_batch_query(
            request.question,
            batch_id,
            lance_path,
            candidate_limit=request.candidate_limit,
            rerank=request.rerank,
        )
        return {
            "batch_id": batch_id,
            "question": request.question,
            "answer": result.answer,
            "retrieved_chunk_ids": list(result.retrieved_chunk_ids),
            "citations": [
                {
                    "claim": citation.claim,
                    "doc_id": citation.doc_id,
                    "page": citation.page,
                    "chunk_id": citation.chunk_id,
                    "verbatim_quote": citation.verbatim_quote,
                }
                for citation in result.citations
            ],
        }

    return app


_INDEX_HTML_PATH = Path(__file__).parent / "static" / "index.html"
