"""Loopback-only local upload and grounded chat API."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from documind.api.jobs import BatchJobManager
from documind.api.routes import (
    ALLOWED_EXTENSIONS,
    COPY_CHUNK_SIZE,
    MAX_FILE_SIZE_BYTES,
    MAX_FILES_PER_UPLOAD,
    MAX_TOTAL_SIZE_BYTES,
    ChatRequest,
    RouteContext,
    register_routes,
    stream_uploads_to_dir,
    validate_uploads,
)
from documind.indexing.pipeline import delete_indexed_document, index_batch
from documind.ingestion.batch import (
    get_batch_progress,
    get_batch_status,
    ingest_directory,
)
from documind.ingestion.checkpoint import CheckpointStore
from documind.rag.service import answer_batch_query

_INDEX_HTML_PATH = Path(__file__).parent / "static" / "index.html"
_MUTATION_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

# Backwards-compatible private aliases
_validate_uploads = validate_uploads
_stream_uploads_to_dir = stream_uploads_to_dir


def _build_route_context(
    db_path: str | Path,
    index_path: str | Path,
    uploads_dir: str | Path,
) -> RouteContext:
    return RouteContext(
        checkpoint_path=Path(db_path),
        lance_path=Path(index_path),
        upload_root=Path(uploads_dir),
        index_html_path=_INDEX_HTML_PATH,
        executor=ThreadPoolExecutor(max_workers=1, thread_name_prefix="documind-ingest"),
        job_manager=BatchJobManager(),
        ingest_fn=lambda: ingest_directory,
        index_fn=lambda: index_batch,
        status_fn=lambda: get_batch_status,
        progress_fn=lambda: get_batch_progress,
        delete_doc_fn=lambda: delete_indexed_document,
        answer_fn=lambda: answer_batch_query,
        store_cls=lambda: CheckpointStore,
    )


def create_app(
    db_path: str | Path = Path(".documind_data") / "documind.sqlite3",
    index_path: str | Path = Path(".documind_data") / "lancedb",
    uploads_dir: str | Path = Path(".documind_data") / "uploads",
) -> FastAPI:
    """Create and configure the loopback-only DocuMind FastAPI application."""
    app = FastAPI(title="DocuMind Local Chat", docs_url=None, redoc_url=None)
    ctx = _build_route_context(db_path, index_path, uploads_dir)

    @app.middleware("http")
    async def reject_cross_origin_mutations(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.method in _MUTATION_METHODS:
            origin = request.headers.get("origin")
            expected_origin = str(request.base_url).rstrip("/")
            if origin is not None and origin.rstrip("/") != expected_origin:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-origin requests are not allowed."},
                )
        return await call_next(request)

    register_routes(app, ctx)
    return app


__all__ = [
    "ALLOWED_EXTENSIONS",
    "COPY_CHUNK_SIZE",
    "MAX_FILES_PER_UPLOAD",
    "MAX_FILE_SIZE_BYTES",
    "MAX_TOTAL_SIZE_BYTES",
    "ChatRequest",
    "create_app",
]
