"""FastAPI route registration for the DocuMind loopback-only local API."""

from __future__ import annotations

import logging
import shutil
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Protocol

from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from documind.api.jobs import (
    BatchJobDependencies,
    BatchJobManager,
    CheckpointStoreProtocol,
    IndexingSummary,
    IngestionSummary,
    build_progress_payload,
    run_batch_job,
    validate_persisted_sources,
)
from documind.rag.answerer import AnswerResult

logger = logging.getLogger(__name__)

MAX_FILES_PER_UPLOAD = 10
MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024
MAX_TOTAL_SIZE_BYTES = 500 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx"}
COPY_CHUNK_SIZE = 1024 * 1024


class ChatRequest(BaseModel):
    """Request schema for batch-scoped grounded chat queries."""

    question: str = Field(min_length=1, max_length=4000)
    candidate_limit: int = Field(default=8, ge=1, le=50)
    rerank: bool = True


class BatchStoreProtocol(CheckpointStoreProtocol, Protocol):
    """Checkpoint store contract needed by upload route handlers."""

    def create_batch(self, batch_id: str, source_dir: str, total_files: int = 0) -> None: ...


@dataclass(frozen=True)
class RouteContext:
    """Runtime paths and callables shared across API route handlers."""

    checkpoint_path: Path
    lance_path: Path
    upload_root: Path
    index_html_path: Path
    executor: ThreadPoolExecutor
    job_manager: BatchJobManager
    ingest_fn: Callable[[], Callable[..., IngestionSummary]]
    index_fn: Callable[[], Callable[..., IndexingSummary]]
    status_fn: Callable[[], Callable[[str, Path], dict[str, str | int] | None]]
    progress_fn: Callable[[], Callable[[str, Path], dict[str, object] | None]]
    delete_doc_fn: Callable[[], Callable[[str, str, Path, Path], str]]
    answer_fn: Callable[[], Callable[..., AnswerResult]]
    store_cls: Callable[[], Callable[[Path], BatchStoreProtocol]]


def validate_uploads(files: list[UploadFile]) -> None:
    """Validate upload count and file extension allowlist before writing to disk."""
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


def stream_uploads_to_dir(files: list[UploadFile], batch_dir: Path) -> None:
    """Stream uploaded files into ``batch_dir`` while enforcing size caps."""
    total_size = 0
    for index, upload in enumerate(files, start=1):
        extension = Path(upload.filename or "").suffix.lower()
        destination = batch_dir / f"upload_{index:02d}{extension}"
        total_size = _copy_upload_file(upload, destination, total_size)


def _copy_upload_file(upload: UploadFile, destination: Path, total_size: int) -> int:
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
    return total_size


def _handle_upload(
    files: list[UploadFile],
    ctx: RouteContext,
) -> JSONResponse:
    validate_uploads(files)
    batch_id = f"batch_{uuid.uuid4().hex}"
    batch_dir = ctx.upload_root / batch_id
    batch_dir.mkdir(parents=True, exist_ok=False)
    try:
        stream_uploads_to_dir(files, batch_dir)
    except HTTPException:
        shutil.rmtree(batch_dir)
        raise

    store_factory = ctx.store_cls()
    try:
        store_factory(ctx.checkpoint_path).create_batch(
            batch_id, str(batch_dir), total_files=len(files)
        )
    except Exception:
        shutil.rmtree(batch_dir)
        logger.exception("Could not initialize uploaded batch %s", batch_id)
        raise

    ctx.job_manager.register(batch_id, total_files=len(files))
    deps = BatchJobDependencies(
        job_manager=ctx.job_manager,
        checkpoint_path=ctx.checkpoint_path,
        lance_path=ctx.lance_path,
        ingest_fn=ctx.ingest_fn(),
        index_fn=ctx.index_fn(),
        status_fn=ctx.status_fn(),
        store_cls=store_factory,
    )
    ctx.executor.submit(run_batch_job, batch_id, batch_dir, deps)
    return JSONResponse(status_code=202, content={"batch_id": batch_id, "status": "queued"})


def _handle_remove_source(
    batch_id: str,
    doc_id: str,
    ctx: RouteContext,
) -> dict[str, object]:
    job = ctx.job_manager.snapshot(batch_id)
    if job is not None and job["stage"] not in {"completed", "failed"}:
        raise HTTPException(
            status_code=409,
            detail="Wait for notebook processing to finish before removing a source.",
        )
    progress = ctx.progress_fn()(batch_id, ctx.checkpoint_path)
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
    source_records = validate_persisted_sources(progress.get("sources"))
    if not any(item.get("doc_id") == doc_id for item in source_records):
        raise HTTPException(status_code=404, detail="Source not found in this batch.")
    try:
        ctx.delete_doc_fn()(batch_id, doc_id, ctx.checkpoint_path, ctx.lance_path)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {
        "batch_id": batch_id,
        "doc_id": doc_id,
        "deleted": True,
        "original_file_retained": True,
    }


def _handle_chat(
    batch_id: str,
    request: ChatRequest,
    ctx: RouteContext,
) -> dict[str, object]:
    batch_status = ctx.status_fn()(batch_id, ctx.checkpoint_path)
    if batch_status is None:
        raise HTTPException(status_code=404, detail="Batch not found.")
    job = ctx.job_manager.snapshot(batch_id)
    if batch_status.get("status") in {"queued", "running"} or (
        job is not None and job["stage"] not in {"completed", "failed"}
    ):
        raise HTTPException(
            status_code=409,
            detail="Wait until notebook processing is complete before asking questions.",
        )
    result = ctx.answer_fn()(
        request.question,
        batch_id,
        ctx.lance_path,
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


def register_routes(app: FastAPI, ctx: RouteContext) -> None:
    """Attach all DocuMind HTTP endpoints to ``app``."""
    router = APIRouter()

    @router.get("/", response_class=HTMLResponse)
    def home() -> str:
        return ctx.index_html_path.read_text(encoding="utf-8")

    @router.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.post("/api/batches")
    def upload_documents(
        files: Annotated[list[UploadFile], File(description="PDF or DOCX files")],
    ) -> JSONResponse:
        return _handle_upload(files, ctx)

    @router.get("/api/batches/{batch_id}/progress")
    def batch_progress(batch_id: str) -> dict[str, object]:
        job = ctx.job_manager.snapshot(batch_id)
        persisted = ctx.progress_fn()(batch_id, ctx.checkpoint_path)
        if job is None and persisted is None:
            raise HTTPException(status_code=404, detail="Batch not found.")
        return build_progress_payload(batch_id, job, persisted)

    @router.delete("/api/batches/{batch_id}/sources/{doc_id}")
    def remove_source(batch_id: str, doc_id: str) -> dict[str, object]:
        return _handle_remove_source(batch_id, doc_id, ctx)

    @router.post("/api/batches/{batch_id}/chat")
    def chat(batch_id: str, request: ChatRequest) -> dict[str, object]:
        return _handle_chat(batch_id, request, ctx)

    app.include_router(router)
