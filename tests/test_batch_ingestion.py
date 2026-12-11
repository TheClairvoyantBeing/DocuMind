from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from documind.cli.main import main
from documind.ingestion import batch
from documind.ingestion.batch import ingest_directory
from documind.ingestion.checkpoint import CheckpointStore
from documind.ingestion.parser import ParsedBlock, ParsedPage


def _parsed_page(page_number: int, text: str) -> ParsedPage:
    return ParsedPage(
        page_number=page_number,
        parser_tier="tier0_native",
        confidence=1.0,
        blocks=(ParsedBlock(text=text, label="text", bbox=None),),
    )


def _write_source(path: Path, content: bytes = b"pdf fixture") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_batch_is_idempotent_and_deduplicates_content(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source_dir = tmp_path / "documents"
    first_pdf = _write_source(source_dir / "a.pdf")
    _write_source(source_dir / "nested" / "copy.pdf")
    database = tmp_path / "state.sqlite"
    parse_calls: list[Path] = []

    def fake_parse(file_path: str | Path, **_kwargs: object) -> tuple[ParsedPage, ...]:
        parse_calls.append(Path(file_path))
        return (_parsed_page(1, "A searchable sentence."),)

    monkeypatch.setattr(batch, "parse_pdf", fake_parse)

    first = ingest_directory(source_dir, database)
    second = ingest_directory(source_dir, database)

    assert first.status == "completed"
    assert first.total_files == 2
    assert first.files_processed == 1
    assert first.files_skipped == 1
    assert first.pages_parsed == 1
    assert second.files_skipped == 2
    assert len(parse_calls) == 1

    store = CheckpointStore(database)
    documents = store.get_resumable_documents(first.batch_id)
    assert documents == []
    row = store.get_document_by_hash(
        first.batch_id,
        hashlib.sha256(first_pdf.read_bytes()).hexdigest(),
    )
    assert row is not None
    assert row["status"] == "indexed"
    assert row["page_count"] == 1


def test_streaming_parse_checkpoints_each_page_before_parser_finishes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source_dir = tmp_path / "documents"
    _write_source(source_dir / "large.pdf")
    database = tmp_path / "state.sqlite"

    def fake_parse(
        _file_path: str | Path,
        *,
        on_page: Callable[[ParsedPage], None],
        on_page_count: Callable[[int], None],
        **_kwargs: object,
    ) -> tuple[ParsedPage, ...]:
        pages = (_parsed_page(1, "First page"), _parsed_page(2, "Second page"))
        on_page_count(len(pages))
        on_page(pages[0])
        with sqlite3.connect(database) as connection:
            checkpointed = connection.execute(
                "SELECT COUNT(*) FROM pages WHERE status = 'parsed'"
            ).fetchone()[0]
        assert checkpointed == 1
        on_page(pages[1])
        return pages

    monkeypatch.setattr(batch, "parse_pdf", fake_parse)

    result = ingest_directory(source_dir, database, batch_id="stream")

    assert result.status == "completed"
    assert result.pages_parsed == 2
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM pages WHERE status = 'parsed'"
        ).fetchone()[0] == 2


def test_bad_pdf_does_not_abort_later_files_and_unsupported_is_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source_dir = tmp_path / "documents"
    _write_source(source_dir / "a-corrupt.pdf", b"broken")
    _write_source(source_dir / "b-good.pdf", b"valid fixture")
    _write_source(source_dir / "c-not-supported.png", b"image data")
    database = tmp_path / "state.sqlite"

    def fake_parse(file_path: str | Path, **_kwargs: object) -> tuple[ParsedPage, ...]:
        if Path(file_path).name == "a-corrupt.pdf":
            raise ValueError("not a valid PDF")
        return (_parsed_page(1, "Good file content."),)

    monkeypatch.setattr(batch, "parse_pdf", fake_parse)

    result = ingest_directory(source_dir, database, batch_id="mixed")

    assert result.status == "completed_with_errors"
    assert result.files_processed == 1
    assert result.files_failed == 2
    batch_record = CheckpointStore(database).get_batch("mixed")
    assert batch_record is not None
    assert batch_record["status"] == "completed_with_errors"

    with sqlite3.connect(database) as connection:
        statuses = dict(
            connection.execute(
                "SELECT file_path, status FROM documents WHERE batch_id = 'mixed'"
            ).fetchall()
        )
    assert statuses[str(source_dir / "a-corrupt.pdf")] == "failed"
    assert statuses[str(source_dir / "b-good.pdf")] == "indexed"
    assert statuses[str(source_dir / "c-not-supported.png")] == "failed"


def test_batch_ingests_docx_and_checkpoints_logical_page_one(
    tmp_path: Path,
) -> None:
    from docx import Document

    source_dir = tmp_path / "documents"
    source_dir.mkdir()
    source = source_dir / "policy.docx"
    document = Document()
    document.add_paragraph("All accounts require multifactor authentication.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Retention"
    table.cell(0, 1).text = "30 days"
    document.save(str(source))

    result = ingest_directory(source_dir, tmp_path / "state.sqlite", batch_id="docx")

    assert result.status == "completed"
    assert result.files_processed == 1
    assert result.pages_parsed == 1
    store = CheckpointStore(tmp_path / "state.sqlite")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    document_row = store.get_document_by_hash("docx", source_hash)
    assert document_row is not None
    assert document_row["status"] == "indexed"
    assert store.get_page_statuses(str(document_row["doc_id"])) == {1: "parsed"}
    with sqlite3.connect(tmp_path / "state.sqlite") as connection:
        content_json = connection.execute(
            "SELECT content_json FROM pages WHERE doc_id = ? AND page_number = 1",
            (document_row["doc_id"],),
        ).fetchone()[0]
    saved = json.loads(content_json)
    assert saved["page_number"] == 1
    assert "Retention | 30 days" in "\n".join(
        block["text"] for block in saved["blocks"]
    )


def test_interrupted_ingest_resumes_at_first_unfinished_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source_dir = tmp_path / "documents"
    pdf_path = _write_source(source_dir / "two-pages.pdf")
    database = tmp_path / "state.sqlite"
    parser_ranges: list[tuple[int, int] | None] = []

    def fake_parse(
        _file_path: str | Path,
        *,
        page_range: tuple[int, int] | None = None,
        **_kwargs: object,
    ) -> tuple[ParsedPage, ...]:
        parser_ranges.append(page_range)
        if page_range is None:
            return (_parsed_page(1, "Page one."), _parsed_page(2, "Page two."))
        assert page_range == (2, 2)
        return (_parsed_page(2, "Page two."),)

    monkeypatch.setattr(batch, "parse_pdf", fake_parse)
    original_upsert_page = CheckpointStore.upsert_page
    fail_once = [True]

    def interrupt_after_first_page(
        store: CheckpointStore,
        doc_id: str,
        page_number: int,
        status: str,
        parser_tier: str | None = None,
        confidence: float | None = None,
        content_json: str | None = None,
        error_message: str | None = None,
    ) -> None:
        original_upsert_page(
            store,
            doc_id,
            page_number,
            status,
            parser_tier,
            confidence,
            content_json,
            error_message,
        )
        if page_number == 1 and fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("simulated interruption after checkpoint")

    monkeypatch.setattr(CheckpointStore, "upsert_page", interrupt_after_first_page)
    first = ingest_directory(source_dir, database, batch_id="resume")
    assert first.files_failed == 1

    monkeypatch.setattr(CheckpointStore, "upsert_page", original_upsert_page)
    second = ingest_directory(source_dir, database, batch_id="resume")

    assert parser_ranges == [None, (2, 2)]
    assert second.status == "completed"
    assert second.files_processed == 1
    assert second.pages_parsed == 1
    store = CheckpointStore(database)
    document = store.get_document_by_hash(
        "resume", hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    )
    assert document is not None
    assert document["status"] == "indexed"
    assert store.get_page_statuses(str(document["doc_id"])) == {1: "parsed", 2: "parsed"}


def test_cli_ingest_and_status_emit_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source_dir = tmp_path / "documents"
    _write_source(source_dir / "a.pdf")
    database = tmp_path / "state.sqlite"
    monkeypatch.setattr(
        batch,
        "parse_pdf",
        lambda *_args, **_kwargs: (_parsed_page(1, "CLI content."),),
    )

    assert main(["ingest", str(source_dir), "--db", str(database)]) == 0
    ingest_output = json.loads(capsys.readouterr().out)
    assert ingest_output["status"] == "completed"
    assert main(["status", ingest_output["batch_id"], "--db", str(database)]) == 0
    status_output = json.loads(capsys.readouterr().out)
    assert status_output["status"] == "completed"
