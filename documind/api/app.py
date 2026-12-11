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
        return _INDEX_HTML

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


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DocuMind</title>
  <style>
    :root {
      color-scheme: light;
      font-family: "Segoe UI", Arial, sans-serif;
      color: #24252b;
      background: #fbfaf7;
      font-synthesis: none;
      text-rendering: optimizeLegibility;
      --ink: #24252b;
      --muted: #73757d;
      --line: #e7e4dd;
      --surface: #fff;
      --accent: #5146b8;
      --accent-soft: #eeecfb;
    }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; }
    button, textarea, input { font: inherit; }
    button { cursor: pointer; }
    button:disabled { cursor: wait; opacity: .55; }
    .app-shell { display: grid; grid-template-columns: 284px minmax(0, 1fr); min-height: 100vh; }
    aside { display: flex; flex-direction: column; gap: 24px; padding: 22px 18px;
      border-right: 1px solid var(--line); background: #f6f5f1; }
    .brand { display: flex; align-items: center; gap: 11px; }
    .brand-mark { display: grid; width: 36px; height: 36px; place-items: center;
      border-radius: 12px; color: white; background: var(--accent); font-weight: 700; }
    .brand-name { font-size: 1.05rem; font-weight: 650; letter-spacing: -.02em; }
    .brand-caption { margin-top: 2px; color: var(--muted); font-size: .78rem; }
    .new-notebook { width: 100%; padding: 11px 14px; border: 1px solid #d9d5eb;
      border-radius: 11px; color: var(--accent); background: white; font-weight: 600; }
    .section-label { margin: 0 0 10px; color: var(--muted); font-size: .74rem;
      font-weight: 700; letter-spacing: .09em; text-transform: uppercase; }
    #drop { padding: 16px 12px; border: 1px dashed #bcb7d8; border-radius: 12px;
      background: rgba(255,255,255,.66); text-align: center; cursor: pointer;
      transition: background .15s, border-color .15s; }
    #drop:hover, #drop.active { border-color: var(--accent); background: var(--accent-soft); }
    .upload-icon { margin-bottom: 7px; color: var(--accent); font-size: 1.35rem; }
    .drop-title { font-size: .88rem; font-weight: 600; }
    .drop-help { margin-top: 5px; color: var(--muted); font-size: .77rem; line-height: 1.4; }
    #source-list { display: grid; gap: 6px; margin: 0; padding: 0; list-style: none; }
    .source-row { display: flex; min-width: 0; align-items: center; gap: 9px;
      padding: 8px; border-radius: 9px; color: #41424a; font-size: .82rem; }
    .source-icon { display: grid; width: 28px; height: 30px; flex: 0 0 auto;
      place-items: center; border: 1px solid var(--line); border-radius: 7px;
      color: #8a4c46; background: white; font-size: .65rem; font-weight: 700; }
    .source-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .source-remove { margin-left: auto; padding: 3px 7px; border: 0; border-radius: 6px;
      color: #777780; background: transparent; font-size: .95rem; }
    .source-remove:hover { color: #a32626; background: #faeaea; }
    .sidebar-spacer { flex: 1; }
    .local-note { padding: 11px; border: 1px solid var(--line); border-radius: 10px;
      color: var(--muted); font-size: .76rem; line-height: 1.45; }
    .workspace { display: flex; min-width: 0; min-height: 100vh; flex-direction: column; }
    .topbar { display: flex; min-height: 68px; align-items: center; justify-content: space-between;
      gap: 16px; padding: 12px clamp(18px, 4vw, 56px); border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,.74); }
    .notebook-title { font-size: .95rem; font-weight: 650; }
    .notebook-caption { margin-top: 3px; color: var(--muted); font-size: .76rem; }
    #batch { width: min(250px, 36vw); padding: 8px 10px; border: 1px solid var(--line);
      border-radius: 9px; color: var(--muted); background: white; font-size: .73rem; }
    .chat-column { display: flex; width: min(820px, 100%); flex: 1; flex-direction: column;
      align-self: center; padding: 0 26px; }
    #messages { display: grid; gap: 30px; padding: 36px 0 28px; }
    .welcome { margin: auto; padding: 9vh 0 4vh; text-align: center; }
    .welcome[hidden] { display: none; }
    .welcome-mark { display: grid; width: 54px; height: 54px; margin: 0 auto 18px;
      place-items: center; border: 1px solid #e2def7; border-radius: 18px;
      color: var(--accent); background: var(--accent-soft); font-size: 1.45rem; }
    .welcome h1 { margin: 0; font-size: clamp(1.7rem, 3.5vw, 2.35rem);
      font-weight: 570; letter-spacing: -.045em; }
    .welcome p { max-width: 460px; margin: 11px auto 23px; color: var(--muted);
      line-height: 1.55; }
    .suggestions { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; }
    .suggestion { padding: 9px 12px; border: 1px solid var(--line); border-radius: 999px;
      color: #54515f; background: white; font-size: .8rem; }
    .suggestion:hover { border-color: #c9c4e7; color: var(--accent); }
    .turn { display: grid; gap: 14px; }
    .question { justify-self: end; max-width: 82%; padding: 12px 16px;
      border-radius: 17px 17px 5px 17px;
      background: #efede8; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.5; }
    .answer-wrap { min-width: 0; }
    .answer-label { margin-bottom: 8px; color: var(--accent); font-size: .74rem;
      font-weight: 700; letter-spacing: .04em; }
    .answer { min-height: 1.5em; white-space: pre-wrap; overflow-wrap: anywhere;
      line-height: 1.7; }
    .typing-cursor::after { display: inline-block; width: 2px; height: 1em;
      margin-left: 3px; background: var(--accent); content: ""; vertical-align: -.12em;
      animation: blink .85s step-end infinite; }
    @keyframes blink { 50% { opacity: 0; } }
    .citations { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 15px; }
    .citation { max-width: 100%; padding: 10px 12px; border: 1px solid var(--line);
      border-radius: 10px; color: #575963; background: white; font-size: .78rem;
      line-height: 1.45; }
    .citation strong { display: block; margin-bottom: 3px; color: #34353d; font-weight: 650; }
    #status { min-height: 1.3em; margin: 0 0 8px; color: var(--muted); font-size: .78rem; }
    #progress-wrap { display: none; margin: 0 0 12px; }
    #progress-wrap.visible { display: block; }
    #progress { width: 100%; height: 7px; accent-color: var(--accent); }
    #progress-note { display: flex; justify-content: space-between; gap: 12px;
      margin-top: 5px; color: var(--muted); font-size: .73rem; }
    .composer-wrap { position: sticky; bottom: 0; padding: 12px 0 20px;
      background: linear-gradient(transparent, #fbfaf7 18%); }
    .composer { display: flex; align-items: flex-end; gap: 10px; padding: 10px 12px 10px 16px;
      border: 1px solid #dedbd4; border-radius: 17px; background: white;
      box-shadow: 0 8px 28px rgba(48, 42, 30, .06); }
    #question { width: 100%; min-height: 44px; max-height: 160px; resize: vertical;
      padding: 11px 0; border: 0; outline: 0; color: var(--ink); background: transparent;
      line-height: 1.45; }
    #question::placeholder { color: #9a9aa0; }
    #send { display: grid; width: 40px; height: 40px; flex: 0 0 auto; place-items: center;
      border: 0; border-radius: 12px; color: white; background: var(--accent); font-size: 1.05rem; }
    .composer-help { margin: 9px 2px 0; color: #929198; font-size: .71rem; text-align: center; }
    #files { display: none; }
    @media (max-width: 760px) {
      .app-shell { grid-template-columns: 1fr; }
      aside { gap: 14px; padding: 13px 16px; border-right: 0;
        border-bottom: 1px solid var(--line); }
      .sidebar-top { display: flex; align-items: center;
        justify-content: space-between; gap: 12px; }
      .new-notebook { width: auto; }
      .source-section { display: grid; grid-template-columns: minmax(140px, .7fr) 1fr;
        align-items: start; gap: 10px; }
      .section-label { grid-column: 1 / -1; margin-bottom: 0; }
      #drop { padding: 11px 8px; }
      .upload-icon { display: none; }
      .drop-help { display: none; }
      #source-list { grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); }
      .local-note, .sidebar-spacer { display: none; }
      .workspace { min-height: 65vh; }
      .chat-column { padding: 0 16px; }
      #messages { padding-top: 24px; }
      .topbar { min-height: 58px; padding: 10px 16px; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { scroll-behavior: auto !important;
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important; transition-duration: .01ms !important; }
    }
  </style>
</head>
<body>
<div class="app-shell">
  <aside aria-label="Notebook sources">
    <div class="sidebar-top">
      <div class="brand">
        <div class="brand-mark" aria-hidden="true">D</div>
        <div><div class="brand-name">DocuMind</div>
          <div class="brand-caption">Your document notebook</div></div>
      </div>
      <button class="new-notebook" id="new-notebook" type="button">＋ New notebook</button>
    </div>
    <section class="source-section" aria-labelledby="sources-heading">
      <h2 class="section-label" id="sources-heading">Sources <span id="source-count"></span></h2>
      <div>
        <div id="drop" role="button" tabindex="0" aria-label="Add PDF or DOCX sources">
          <div class="upload-icon" aria-hidden="true">＋</div>
          <div class="drop-title">Add sources</div>
          <div class="drop-help">Drop PDF or DOCX files here, or browse your computer</div>
          <input id="files" type="file" accept=".pdf,.docx" multiple>
        </div>
        <ul id="source-list" aria-label="Uploaded sources"></ul>
      </div>
    </section>
    <div class="sidebar-spacer"></div>
    <div class="local-note">🔒 Your documents stay on this computer. Answers are
      grounded in your sources.</div>
  </aside>
  <section class="workspace" aria-label="Notebook chat">
    <header class="topbar">
      <div><div class="notebook-title" id="notebook-title">Untitled notebook</div>
        <div class="notebook-caption">Private workspace · local processing</div></div>
      <input id="batch" autocomplete="off" aria-label="Current batch ID"
        placeholder="Upload sources to begin">
    </header>
    <main class="chat-column">
      <div id="messages">
        <section class="welcome" id="welcome">
          <div class="welcome-mark" aria-hidden="true">✦</div>
          <h1>What would you like to understand?</h1>
          <p>Add your documents, then ask questions to explore key ideas, find
            details, and compare information across your sources.</p>
          <div class="suggestions" aria-label="Suggested questions">
            <button class="suggestion" type="button">Summarize these documents</button>
            <button class="suggestion" type="button">What are the key dates?</button>
            <button class="suggestion" type="button">Find the main obligations</button>
          </div>
        </section>
      </div>
      <div class="sidebar-spacer"></div>
      <div class="composer-wrap">
        <p id="status" role="status" aria-live="polite"></p>
        <div id="progress-wrap">
          <progress id="progress" max="100" value="0"></progress>
          <div id="progress-note"><span id="progress-detail"></span>
            <span id="progress-eta"></span></div>
        </div>
        <form class="composer" id="chat-form">
          <textarea id="question" aria-label="Your question" rows="1"
            placeholder="Ask a question about your sources…" required></textarea>
          <button id="send" type="submit" aria-label="Send question" title="Send">↑</button>
        </form>
        <p class="composer-help">Answers may be imperfect. Verify important details
          in the cited source.</p>
      </div>
    </main>
  </section>
</div>
<script>
const drop = document.getElementById("drop");
const picker = document.getElementById("files");
const status = document.getElementById("status");
const batch = document.getElementById("batch");
const messages = document.getElementById("messages");
const sourceList = document.getElementById("source-list");
const sendButton = document.getElementById("send");
const questionInput = document.getElementById("question");
let busy = false;
let processing = false;
let notebookReady = false;
let animationToken = 0;
const sourceLabels = new Map();

function setBusy(value) {
  busy = value;
  sendButton.disabled = value || !notebookReady;
  questionInput.disabled = value || !notebookReady;
  picker.disabled = value || processing;
  document.getElementById("new-notebook").disabled = value || processing;
}

function showSources(sources) {
  sourceList.replaceChildren();
  for (const source of sources) {
    const row = document.createElement("li");
    row.className = "source-row";
    const icon = document.createElement("span");
    icon.className = "source-icon";
    icon.textContent = source.name.toLowerCase().endsWith(".docx") ? "DOCX" : "PDF";
    const name = document.createElement("span");
    name.className = "source-name";
    name.textContent = sourceLabels.get(source.name) || source.name;
    name.title = name.textContent;
    const remove = document.createElement("button");
    remove.className = "source-remove";
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "Remove source from this notebook";
    remove.setAttribute("aria-label", `Remove ${name.textContent}`);
    remove.dataset.docId = source.doc_id;
    remove.disabled = processing || busy;
    row.append(icon, name, remove);
    sourceList.append(row);
  }
  document.getElementById("source-count").textContent =
    sources.length ? `(${sources.length})` : "";
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) return "";
  const minutes = Math.max(1, Math.round(seconds / 60));
  if (minutes < 60) return `~${minutes} min left`;
  const hours = Math.floor(minutes / 60);
  return `~${hours} hr ${minutes % 60} min left`;
}

function updateProgress(data) {
  const progressWrap = document.getElementById("progress-wrap");
  const progress = document.getElementById("progress");
  const detail = document.getElementById("progress-detail");
  const eta = document.getElementById("progress-eta");
  const active = !["completed", "failed", "interrupted"].includes(data.status);
  processing = active;
  notebookReady = data.status === "completed";
  progressWrap.classList.toggle("visible", active);
  const hasProgress = typeof data.progress_percent === "number";
  if (hasProgress) progress.value = data.progress_percent;
  else progress.removeAttribute("value");
  const phase = {
    queued: "Queued",
    parsing: "Extracting text",
    ocr: "OCR and layout extraction",
    indexing: "Embedding and indexing",
    completed: "Ready",
    failed: "Failed",
    interrupted: "Processing interrupted",
  }[data.stage] || data.stage;
  const percent = hasProgress ? ` · ${data.progress_percent}%` : "";
  const pages = data.pages_total
    ? data.page_counts_complete
      ? `${data.pages_parsed}/${data.pages_total} pages parsed, ${data.pages_indexed} indexed`
      : `${data.pages_parsed} pages parsed · ${data.pages_total} pages discovered`
    : "";
  detail.textContent = `${phase}${percent}${pages ? ` · ${pages}` : ""}`;
  eta.textContent = active
    ? (data.eta_seconds === null
      ? "Estimating time…"
      : `${formatDuration(data.eta_seconds)} · rough estimate`)
    : "";
  if (data.status === "completed") {
    status.textContent = `Notebook ready · ${data.pages_indexed} pages indexed.`;
  } else if (data.status === "failed") {
    status.textContent = data.error || "Processing failed. Check the failed sources.";
  } else if (data.status === "interrupted") {
    status.textContent =
      "Processing was interrupted. Resume this batch with the CLI before removing sources.";
  } else {
    status.textContent =
      `${phase} · ${data.files_completed}/${data.files_total} files complete`;
  }
  showSources(data.sources);
  setBusy(busy);
}

drop.addEventListener("click", (event) => {
  if (event.target !== picker) picker.click();
});
drop.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") picker.click();
});
for (const name of ["dragenter", "dragover"]) {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.add("active");
  });
}
for (const name of ["dragleave", "drop"]) {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.remove("active");
  });
}
drop.addEventListener("drop", (event) => upload(event.dataTransfer.files));
picker.addEventListener("change", () => upload(picker.files));
document.getElementById("new-notebook").addEventListener("click", () => {
  animationToken += 1;
  batch.value = "";
  questionInput.value = "";
  notebookReady = false;
  processing = false;
  sourceLabels.clear();
  sourceList.replaceChildren();
  document.getElementById("source-count").textContent = "";
  document.getElementById("notebook-title").textContent = "Untitled notebook";
  document.getElementById("progress-wrap").classList.remove("visible");
  document.getElementById("progress").value = 0;
  const welcome = document.getElementById("welcome");
  welcome.hidden = false;
  messages.replaceChildren(welcome);
  status.textContent = "Add sources to start a new notebook.";
  setBusy(false);
});
document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.textContent;
    questionInput.focus();
  });
});

async function upload(files) {
  if (!files.length || busy) return;
  const selectedFiles = Array.from(files);
  setBusy(true);
  status.textContent = "Uploading files…";
  const progressWrap = document.getElementById("progress-wrap");
  const progress = document.getElementById("progress");
  const detail = document.getElementById("progress-detail");
  const eta = document.getElementById("progress-eta");
  progressWrap.classList.add("visible");
  progress.value = 0;
  detail.textContent = "Uploading";
  eta.textContent = "";
  const form = new FormData();
  for (const file of selectedFiles) form.append("files", file);
  try {
    const data = await new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      request.open("POST", "/api/batches");
      request.upload.addEventListener("progress", (event) => {
        if (!event.lengthComputable) return;
        const percent = Math.round((event.loaded / event.total) * 100);
        progress.value = percent;
        status.textContent = `Uploading files… ${percent}%`;
      });
      request.addEventListener("load", () => {
        let response;
        try {
          response = JSON.parse(request.responseText);
        } catch {
          reject(new Error("The server returned an invalid upload response."));
          return;
        }
        if (request.status < 200 || request.status >= 300) {
          reject(new Error(response.detail || "Upload failed."));
          return;
        }
        resolve(response);
      });
      request.addEventListener("error", () => reject(new Error("Upload network error.")));
      request.send(form);
    });
    batch.value = data.batch_id;
    notebookReady = false;
    processing = true;
    sourceLabels.clear();
    selectedFiles.forEach((file, index) => {
      const extension = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
      sourceLabels.set(
        `upload_${String(index + 1).padStart(2, "0")}${extension}`,
        file.name,
      );
    });
    document.getElementById("notebook-title").textContent =
      selectedFiles.length === 1 ? selectedFiles[0].name : `${selectedFiles.length} sources`;
    showSources([]);
    const welcome = document.getElementById("welcome");
    welcome.hidden = false;
    messages.replaceChildren(welcome);
    setBusy(false);
    await pollProgress(data.batch_id);
  } catch (error) {
    status.textContent = error instanceof Error ? error.message : "Upload failed.";
    progressWrap.classList.remove("visible");
  } finally {
    picker.value = "";
    if (!processing) setBusy(false);
  }
}

async function pollProgress(batchId) {
  while (batch.value === batchId) {
    try {
      const response = await fetch(
        `/api/batches/${encodeURIComponent(batchId)}/progress`
      );
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Could not read processing status.");
      }
      updateProgress(data);
      if (!processing) return;
    } catch (error) {
      status.textContent =
        `Progress update unavailable; retrying. ${
          error instanceof Error ? error.message : "Network error."
        }`;
    }
    await new Promise((resolve) => window.setTimeout(resolve, 1000));
  }
}

sourceList.addEventListener("click", async (event) => {
  const button = event.target.closest(".source-remove");
  if (!button || button.disabled || !batch.value) return;
  if (!window.confirm(
    "Remove this source from the notebook? Its notebook data will be deleted, " +
      "but the original file will be kept."
  )) {
    return;
  }
  button.disabled = true;
  status.textContent = "Removing source from notebook…";
  try {
    const response = await fetch(
      `/api/batches/${encodeURIComponent(batch.value)}/sources/` +
        encodeURIComponent(button.dataset.docId),
      {method: "DELETE"}
    );
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not remove source.");
    const progressResponse = await fetch(
      `/api/batches/${encodeURIComponent(batch.value)}/progress`
    );
    const progressData = await progressResponse.json();
    if (!progressResponse.ok) {
      throw new Error(progressData.detail || "Could not refresh notebook sources.");
    }
    updateProgress(progressData);
    const welcome = document.getElementById("welcome");
    welcome.hidden = progressData.sources.length > 0;
    if (progressData.sources.length === 0) {
      messages.replaceChildren(welcome);
    } else {
      messages.replaceChildren(welcome);
      welcome.hidden = true;
    }
    status.textContent = "Source removed from notebook data. The original file was kept.";
  } catch (error) {
    status.textContent = error instanceof Error ? error.message : "Could not remove source.";
    button.disabled = false;
  }
});
function typeAnswer(target, text) {
  const token = ++animationToken;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches || text.length < 2) {
    target.textContent = text;
    return Promise.resolve();
  }
  target.classList.add("typing-cursor");
  target.textContent = "";
  const delay = Math.min(16, 1600 / text.length);
  return new Promise((resolve) => {
    let index = 0;
    function typeNext() {
      if (token !== animationToken) {
        resolve();
        return;
      }
      target.textContent = text.slice(0, ++index);
      if (index >= text.length) {
        target.classList.remove("typing-cursor");
        resolve();
        return;
      }
      window.setTimeout(typeNext, delay);
    }
    typeNext();
  });
}

document.getElementById("chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  const question = questionInput.value.trim();
  if (!batch.value.trim() || !question) {
    status.textContent = !batch.value.trim()
      ? "Add sources to your notebook before asking a question."
      : "Enter a question to continue.";
    return;
  }
  setBusy(true);
  const welcome = document.getElementById("welcome");
  if (welcome) welcome.hidden = true;
  const item = document.createElement("article");
  item.className = "turn";
  const questionRow = document.createElement("div");
  questionRow.className = "question";
  questionRow.textContent = question;
  const answerWrap = document.createElement("div");
  answerWrap.className = "answer-wrap";
  const label = document.createElement("div");
  label.className = "answer-label";
  label.textContent = "DOCUMIND";
  const answer = document.createElement("div");
  answer.className = "answer";
  answerWrap.append(label, answer);
  item.append(questionRow, answerWrap);
  messages.append(item);
  questionInput.value = "";
  status.textContent = "Searching your sources and checking citations…";
  try {
    const response = await fetch(`/api/batches/${encodeURIComponent(batch.value)}/chat`, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Question failed.");
    await typeAnswer(answer, data.answer);
    for (const citation of data.citations) {
      const source = document.createElement("div");
      source.className = "citation";
      const sourceName = document.createElement("strong");
      sourceName.textContent = `${citation.doc_id} · page ${citation.page}`;
      const quote = document.createElement("span");
      quote.textContent = `“${citation.verbatim_quote}”`;
      source.append(sourceName, quote);
      let citationList = answerWrap.querySelector(".citations");
      if (!citationList) {
        citationList = document.createElement("div");
        citationList.className = "citations";
        answerWrap.append(citationList);
      }
      citationList.append(source);
    }
    status.textContent = data.citations.length
      ? `Answer ready with ${data.citations.length} verified citation(s).`
      : "Answer ready.";
    item.scrollIntoView({behavior: "smooth", block: "nearest"});
  } catch (error) {
    item.remove();
    status.textContent = error instanceof Error ? error.message : "Question failed.";
  } finally {
    setBusy(false);
    questionInput.focus();
  }
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    document.getElementById("chat-form").requestSubmit();
  }
});
</script>
</body>
</html>"""
