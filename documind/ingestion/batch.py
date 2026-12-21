"""Fault-isolated, resumable PDF batch ingestion."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from documind.ingestion.checkpoint import CheckpointStore
from documind.ingestion.parser import ParsedPage, parse_docx, parse_pdf

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
EXCLUDED_DIRECTORIES = {".documind_data", ".git", ".venv", "__pycache__"}
HASH_CHUNK_SIZE = 1024 * 1024
MAX_ERROR_LENGTH = 2000


@dataclass(frozen=True)
class BatchResult:
    batch_id: str
    status: str
    total_files: int
    files_processed: int
    files_skipped: int
    files_failed: int
    pages_parsed: int

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def discover_files(source_dir: str | Path) -> tuple[Path, ...]:
    """Return regular, non-symlink files in deterministic relative-path order."""
    root = Path(source_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {root}")

    files = (
        path
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and not EXCLUDED_DIRECTORIES.intersection(path.relative_to(root).parts[:-1])
    )
    return tuple(sorted(files, key=lambda path: path.relative_to(root).as_posix().casefold()))


def default_batch_id(source_dir: str | Path) -> str:
    root = Path(source_dir).expanduser().resolve(strict=True)
    digest = hashlib.sha256(str(root).casefold().encode("utf-8")).hexdigest()[:16]
    return f"batch_{digest}"


def _hash_file(file_path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with file_path.open("rb") as source:
        while chunk := source.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _document_id(batch_id: str, file_hash: str) -> str:
    identity = hashlib.sha256(f"{batch_id}\0{file_hash}".encode()).hexdigest()
    return f"doc_{identity[:24]}"


def _error_text(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[:MAX_ERROR_LENGTH]


def _record_hash_failure(
    store: CheckpointStore, batch_id: str, file_path: Path, error: Exception
) -> None:
    resolved_path = str(file_path.absolute())
    path_digest = hashlib.sha256(resolved_path.casefold().encode("utf-8")).hexdigest()
    unavailable_hash = f"unreadable:{path_digest}"
    error_message = f"Unable to hash source; {_error_text(error)}"
    store.upsert_document(
        _document_id(batch_id, unavailable_hash),
        batch_id,
        resolved_path,
        unavailable_hash,
        0,
        status="failed",
        error_message=error_message,
    )
    logger.exception("Could not read file for hashing: %s", file_path)


def _first_unfinished_page(
    page_count: int, page_statuses: dict[int, str]
) -> int | None:
    for page_number in range(1, page_count + 1):
        if page_statuses.get(page_number) not in {"parsed", "indexed"}:
            return page_number
    return None


def _persist_pages(
    store: CheckpointStore, doc_id: str, pages: tuple[ParsedPage, ...]
) -> int:
    for page in pages:
        store.upsert_page(
            doc_id,
            page.page_number,
            status="parsed",
            parser_tier=page.parser_tier,
            confidence=page.confidence,
            content_json=page.to_json(),
        )
    return len(pages)


class _DocumentProgress:
    def __init__(
        self,
        store: CheckpointStore,
        doc_id: str,
        page_statuses: dict[int, str],
        on_stage: Callable[[str], None] | None,
    ) -> None:
        self.store = store
        self.doc_id = doc_id
        self.checkpointed_pages = {
            number
            for number, status in page_statuses.items()
            if status in {"parsed", "indexed"}
        }
        self.page_count = 0
        self.pages_parsed = 0
        self.on_stage = on_stage

    def save_page(self, page: ParsedPage) -> None:
        if page.page_number in self.checkpointed_pages:
            return
        self.pages_parsed += _persist_pages(self.store, self.doc_id, (page,))
        self.checkpointed_pages.add(page.page_number)

    def save_page_count(self, count: int) -> None:
        self.page_count = count
        self.store.set_document_page_count(self.doc_id, count)

    def set_stage(self, stage: str) -> None:
        if self.on_stage is not None:
            self.on_stage(stage)


def ingest_directory(
    source_dir: str | Path,
    db_path: str | Path,
    *,
    batch_id: str | None = None,
    max_cpu_workers: int = 1,
    on_stage: Callable[[str], None] | None = None,
) -> BatchResult:
    """Ingest supported documents one at a time, isolating failures per file."""
    if not 1 <= max_cpu_workers <= 2:
        raise ValueError("max_cpu_workers must be between 1 and 2")
    root = Path(source_dir).expanduser().resolve(strict=True)
    files = discover_files(root)
    selected_batch_id = batch_id or default_batch_id(root)
    if not selected_batch_id.strip():
        raise ValueError("batch_id must not be empty")

    store = CheckpointStore(db_path)
    store.create_batch(selected_batch_id, str(root), total_files=len(files))
    store.set_batch_status(selected_batch_id, "running")

    files_processed = 0
    files_skipped = 0
    files_failed = 0
    pages_parsed = 0

    for file_path in files:
        if on_stage is not None:
            on_stage("parsing")
        resolved_path = str(file_path.resolve())
        try:
            file_hash, file_size = _hash_file(file_path)
        except OSError as error:
            _record_hash_failure(store, selected_batch_id, file_path, error)
            files_failed += 1
            continue

        existing = store.get_document_by_hash(selected_batch_id, file_hash)
        if existing is not None and existing["status"] == "indexed":
            files_skipped += 1
            continue

        doc_id = (
            str(existing["doc_id"])
            if existing is not None
            else _document_id(selected_batch_id, file_hash)
        )
        extension = file_path.suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            error_message = (
                f"Unsupported file extension {extension or '(none)'}; "
                "supported formats are PDF and DOCX."
            )
            store.upsert_document(
                doc_id,
                selected_batch_id,
                resolved_path,
                file_hash,
                file_size,
                status="failed",
                error_message=error_message,
            )
            logger.warning("%s: %s", error_message, file_path)
            files_failed += 1
            continue

        store.upsert_document(
            doc_id,
            selected_batch_id,
            resolved_path,
            file_hash,
            file_size,
            status="processing",
        )

        try:
            page_statuses = store.get_page_statuses(doc_id)
            document_progress = _DocumentProgress(
                store,
                doc_id,
                page_statuses,
                on_stage,
            )
            document = store.get_document_by_hash(selected_batch_id, file_hash)
            page_count = int(document["page_count"] or 0) if document else 0

            if page_count:
                first_page = _first_unfinished_page(page_count, page_statuses)
                if first_page is None:
                    store.set_document_status(doc_id, "indexed")
                    files_skipped += 1
                    continue
                pages = _parse_file(
                    file_path,
                    extension,
                    ParseFileOptions(
                        max_cpu_workers=max_cpu_workers,
                        page_range=(first_page, page_count),
                        on_page=document_progress.save_page,
                        on_page_count=document_progress.save_page_count,
                        on_stage=on_stage,
                        stream_pages=True,
                    ),
                )
            else:
                pages = _parse_file(
                    file_path,
                    extension,
                    ParseFileOptions(
                        max_cpu_workers=max_cpu_workers,
                        on_page=document_progress.save_page,
                        on_page_count=document_progress.save_page_count,
                        on_stage=on_stage,
                        stream_pages=True,
                    ),
                )
                page_count = document_progress.page_count
                if page_count == 0:
                    page_count = max((page.page_number for page in pages), default=0)
                    store.set_document_page_count(doc_id, page_count)

            for page in pages:
                document_progress.save_page(page)
            pages_parsed += document_progress.pages_parsed

            final_statuses = store.get_page_statuses(doc_id)
            if _first_unfinished_page(page_count, final_statuses) is not None:
                raise RuntimeError(
                    f"Parser returned incomplete pages for {file_path.name}"
                )
            store.set_document_status(doc_id, "indexed")
            files_processed += 1
        except Exception as error:
            error_message = _error_text(error)
            store.set_document_status(doc_id, "failed", error_message)
            logger.exception("Failed to ingest %s", file_path)
            files_failed += 1

    status = "completed_with_errors" if files_failed else "completed"
    store.set_batch_status(selected_batch_id, status)
    return BatchResult(
        batch_id=selected_batch_id,
        status=status,
        total_files=len(files),
        files_processed=files_processed,
        files_skipped=files_skipped,
        files_failed=files_failed,
        pages_parsed=pages_parsed,
    )


@dataclass(frozen=True)
class ParseFileOptions:
    """Options passed when dispatching a file to the PDF or DOCX parser."""

    max_cpu_workers: int
    page_range: tuple[int, int] | None = None
    on_page: Callable[[ParsedPage], None] | None = None
    on_page_count: Callable[[int], None] | None = None
    on_stage: Callable[[str], None] | None = None
    stream_pages: bool = False


def _parse_file(
    file_path: Path,
    extension: str,
    options: ParseFileOptions,
) -> tuple[ParsedPage, ...]:
    if extension == ".pdf":
        return parse_pdf(
            file_path,
            max_cpu_workers=options.max_cpu_workers,
            page_range=options.page_range,
            on_page=options.on_page,
            on_page_count=options.on_page_count,
            on_stage=options.on_stage,
            stream_pages=options.stream_pages,
        )
    if extension == ".docx":
        if options.page_range is not None and options.page_range != (1, 1):
            raise ValueError("DOCX checkpoints use one logical page")
        return parse_docx(
            file_path,
            on_page=options.on_page,
            on_page_count=options.on_page_count,
        )
    raise ValueError(f"Unsupported document format: {extension}")


def get_batch_status(
    batch_id: str, db_path: str | Path
) -> dict[str, str | int] | None:
    """Return persisted batch metadata, or None when the batch does not exist."""
    store = CheckpointStore(db_path)
    batch = store.get_batch(batch_id)
    if batch is None:
        return None
    return {
        "batch_id": str(batch["batch_id"]),
        "source_dir": str(batch["source_dir"]),
        "status": str(batch["status"]),
        "total_files": int(batch["total_files"]),
    }


def get_batch_progress(
    batch_id: str, db_path: str | Path
) -> dict[str, object] | None:
    """Return persisted document/page progress for a batch."""
    database = Path(db_path)
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        batch = connection.execute(
            "SELECT batch_id, status, total_files FROM batches WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
        if batch is None:
            return None
        documents = connection.execute(
            """
            SELECT d.doc_id, d.file_path, d.status, d.page_count,
                   COUNT(p.page_id) AS pages_discovered,
                   SUM(CASE WHEN p.status IN ('parsed', 'indexed') THEN 1 ELSE 0 END)
                       AS pages_parsed,
                   SUM(CASE WHEN p.status = 'indexed' THEN 1 ELSE 0 END)
                       AS pages_indexed
            FROM documents AS d
            LEFT JOIN pages AS p ON p.doc_id = d.doc_id
            WHERE d.batch_id = ?
            GROUP BY d.doc_id
            ORDER BY d.file_path
            """,
            (batch_id,),
        ).fetchall()
    sources = [
        {
            "doc_id": str(row["doc_id"]),
            "name": Path(str(row["file_path"])).name,
            "status": str(row["status"]),
            "page_count": int(row["page_count"] or 0),
            "pages_discovered": int(row["pages_discovered"] or 0),
            "pages_parsed": int(row["pages_parsed"] or 0),
            "pages_indexed": int(row["pages_indexed"] or 0),
        }
        for row in documents
    ]
    return {
        "batch_id": str(batch["batch_id"]),
        "status": str(batch["status"]),
        "total_files": int(batch["total_files"]),
        "sources": sources,
    }
