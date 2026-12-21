"""Loopback-only local upload and grounded chat API."""

from __future__ import annotations

import logging
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from documind.api.jobs import (
    BatchJobManager,
    build_progress_payload,
    run_batch_job,
    validate_persisted_sources,
)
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
_INDEX_HTML_PATH = Path(__file__).parent / "static" / "index.html"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    candidate_limit: int = Field(default=8, ge=1, le=50)
    rerank: bool = True


def _validate_uploads(files: list[UploadFile]) -> None:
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


def _stream_uploads_to_dir(files: list[UploadFile], batch_dir: Path) -> None:
    total_size = 0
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
    job_manager = BatchJobManager()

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
        _validate_uploads(files)
        batch_id = f"batch_{uuid.uuid4().hex}"
        batch_dir = upload_root / batch_id
        batch_dir.mkdir(parents=True, exist_ok=False)
        try:
            _stream_uploads_to_dir(files, batch_dir)
        except HTTPException:
            shutil.rmtree(batch_dir)
            raise

        try:
            CheckpointStore(checkpoint_path).create_batch(
                batch_id, str(batch_dir), total_files=len(files)
            )
        except Exception:
            shutil.rmtree(batch_dir)
            logger.exception("Could not initialize uploaded batch %s", batch_id)
            raise

        job_manager.register(batch_id, total_files=len(files))
        executor.submit(
            run_batch_job,
            job_manager,
            batch_id,
            batch_dir,
            checkpoint_path,
            lance_path,
            ingest_fn=ingest_directory,
            index_fn=index_batch,
            status_fn=get_batch_status,
            store_cls=CheckpointStore,
        )
        return JSONResponse(
            status_code=202, content={"batch_id": batch_id, "status": "queued"}
        )

    @app.get("/api/batches/{batch_id}/progress")
    def batch_progress(batch_id: str) -> dict[str, object]:
        job = job_manager.snapshot(batch_id)
        persisted = get_batch_progress(batch_id, checkpoint_path)
        if job is None and persisted is None:
            raise HTTPException(status_code=404, detail="Batch not found.")
        return build_progress_payload(batch_id, job, persisted)

    @app.delete("/api/batches/{batch_id}/sources/{doc_id}")
    def remove_source(batch_id: str, doc_id: str) -> dict[str, object]:
        job = job_manager.snapshot(batch_id)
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
        source_records = validate_persisted_sources(progress.get("sources"))
        if not any(item.get("doc_id") == doc_id for item in source_records):
            raise HTTPException(status_code=404, detail="Source not found in this batch.")
        try:
            delete_indexed_document(batch_id, doc_id, checkpoint_path, lance_path)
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
        job = job_manager.snapshot(batch_id)
        if (
            batch_status.get("status") in {"queued", "running"}
            or (job is not None and job["stage"] not in {"completed", "failed"})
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
