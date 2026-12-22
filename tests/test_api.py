from __future__ import annotations

import io
import sqlite3
import time
from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient

from documind.api import app as api
from documind.indexing.pipeline import IndexBatchResult
from documind.ingestion.batch import BatchResult
from documind.ingestion.checkpoint import CheckpointStore
from documind.rag.answerer import AnswerResult
from documind.rag.verifier import Citation


def _wait_for_batch(client: TestClient, batch_id: str) -> dict[str, object]:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"/api/batches/{batch_id}/progress")
        assert response.status_code == 200
        data = response.json()
        if data["status"] in {"completed", "failed"}:
            return data
        time.sleep(0.01)
    raise AssertionError(f"Batch did not finish: {batch_id}")


def test_upload_indexes_files_and_rejects_traversal_filename(
    monkeypatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def fake_ingest(
        source_dir: Path,
        db_path: Path,
        *,
        batch_id: str,
        **_kwargs: object,
    ) -> BatchResult:
        captured["source_dir"] = source_dir
        captured["batch_id"] = batch_id
        checkpoint = CheckpointStore(db_path)
        checkpoint.create_batch(batch_id, str(source_dir), total_files=1)
        checkpoint.upsert_document(
            "doc-test",
            batch_id,
            str(source_dir / "upload_01.docx"),
            "test-hash",
            10,
            status="indexed",
        )
        checkpoint.set_document_page_count("doc-test", 1)
        checkpoint.upsert_page("doc-test", 1, status="parsed")
        return BatchResult(batch_id, "completed", 1, 1, 0, 0, 1)

    def fake_index(batch_id: str, db_path: Path, index_path: Path) -> IndexBatchResult:
        captured["indexed_batch_id"] = batch_id
        return IndexBatchResult(batch_id, 1, 1, 2)

    monkeypatch.setattr(api, "ingest_directory", fake_ingest)
    monkeypatch.setattr(api, "index_batch", fake_index)
    client = TestClient(
        api.create_app(
            tmp_path / "state.sqlite",
            tmp_path / "index",
            tmp_path / "uploads",
        )
    )

    response = client.post(
        "/api/batches",
        files=[
            ("files", ("../../policy.docx", io.BytesIO(b"docx bytes"), "application/octet-stream"))
        ],
    )

    assert response.status_code == 202
    data = response.json()
    assert data["batch_id"].startswith("batch_")
    assert data["status"] == "queued"
    initial_progress = client.get(
        f"/api/batches/{data['batch_id']}/progress"
    )
    assert initial_progress.status_code == 200
    assert initial_progress.json()["files_total"] == 1
    progress = _wait_for_batch(client, data["batch_id"])
    assert progress["status"] == "completed"
    assert captured["indexed_batch_id"] == data["batch_id"]
    source_value = captured["source_dir"]
    assert isinstance(source_value, Path)
    source_dir = source_value
    assert source_dir.parent == tmp_path / "uploads"
    assert (source_dir / "upload_01.docx").read_bytes() == b"docx bytes"


def test_upload_rejects_unsupported_extensions(monkeypatch, tmp_path: Path) -> None:
    client = TestClient(
        api.create_app(
            tmp_path / "state.sqlite",
            tmp_path / "index",
            tmp_path / "uploads",
        )
    )
    response = client.post(
        "/api/batches",
        files=[("files", ("image.png", io.BytesIO(b"image"), "image/png"))],
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "Only PDF and DOCX uploads are supported."


def test_progress_marks_persisted_running_batch_as_interrupted(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "state.sqlite"
    checkpoint = CheckpointStore(db_path)
    checkpoint.create_batch("interrupted", str(tmp_path), total_files=1)
    checkpoint.set_batch_status("interrupted", "running")
    client = TestClient(api.create_app(db_path, tmp_path / "index", tmp_path / "uploads"))

    response = client.get("/api/batches/interrupted/progress")

    assert response.status_code == 200
    assert response.json()["status"] == "interrupted"
    assert response.json()["stage"] == "interrupted"
    removal = client.delete(
        "/api/batches/interrupted/sources/doc-not-yet-validated"
    )
    assert removal.status_code == 409


def test_upload_runs_real_docx_ingestion_and_stores_page_content(
    monkeypatch, tmp_path: Path
) -> None:
    document = Document()
    document.add_paragraph("Retention period: 30 days.")
    buffer = io.BytesIO()
    document.save(buffer)
    def fake_index(batch_id: str, db: Path, _index: Path) -> IndexBatchResult:
        with sqlite3.connect(db) as connection:
            connection.execute("UPDATE pages SET status = 'indexed'")
        return IndexBatchResult(batch_id, 1, 1, 1)

    monkeypatch.setattr(api, "index_batch", fake_index)
    db_path = tmp_path / "state.sqlite"
    client = TestClient(
        api.create_app(db_path, tmp_path / "index", tmp_path / "uploads")
    )

    response = client.post(
        "/api/batches",
        files=[
            (
                "files",
                ("policy.docx", io.BytesIO(buffer.getvalue()), "application/octet-stream"),
            )
        ],
    )

    assert response.status_code == 202
    result = response.json()
    progress = _wait_for_batch(client, result["batch_id"])
    assert progress["status"] == "completed"
    assert progress["files_completed"] == 1
    assert progress["pages_parsed"] == 1
    assert progress["pages_indexed"] == 1
    assert progress["page_counts_complete"] is True
    assert progress["progress_percent"] == 100.0
    status = api.get_batch_status(result["batch_id"], db_path)
    assert status is not None
    assert status["status"] == "completed"

    with sqlite3.connect(db_path) as connection:
        content_json = connection.execute(
            "SELECT content_json FROM pages"
        ).fetchone()[0]
    assert "Retention period: 30 days." in content_json


def test_remove_source_deletes_notebook_data_but_keeps_uploaded_copy(
    monkeypatch, tmp_path: Path
) -> None:
    db_path = tmp_path / "state.sqlite"
    uploads = tmp_path / "uploads"

    def fake_ingest(
        source_dir: Path,
        checkpoint_path: Path,
        *,
        batch_id: str,
        **_kwargs: object,
    ) -> BatchResult:
        checkpoint = CheckpointStore(checkpoint_path)
        checkpoint.create_batch(batch_id, str(source_dir), total_files=1)
        checkpoint.upsert_document(
            "doc-only",
            batch_id,
            str(source_dir / "upload_01.pdf"),
            "only-source",
            12,
            status="indexed",
        )
        checkpoint.set_document_page_count("doc-only", 1)
        checkpoint.upsert_page("doc-only", 1, status="parsed")
        return BatchResult(batch_id, "completed", 1, 1, 0, 0, 1)

    monkeypatch.setattr(api, "ingest_directory", fake_ingest)
    monkeypatch.setattr(
        api,
        "index_batch",
        lambda batch_id, _db, _index: IndexBatchResult(batch_id, 1, 1, 0),
    )
    client = TestClient(api.create_app(db_path, tmp_path / "index", uploads))
    uploaded = client.post(
        "/api/batches",
        files=[("files", ("policy.pdf", io.BytesIO(b"pdf bytes"), "application/pdf"))],
    )
    assert uploaded.status_code == 202
    batch_id = uploaded.json()["batch_id"]
    progress = _wait_for_batch(client, batch_id)
    sources = progress["sources"]
    assert isinstance(sources, list)
    source = sources[0]
    assert isinstance(source, dict)
    managed_copy = uploads / batch_id / "upload_01.pdf"
    assert managed_copy.read_bytes() == b"pdf bytes"

    response = client.delete(
        f"/api/batches/{batch_id}/sources/{source['doc_id']}"
    )

    assert response.status_code == 200
    assert response.json()["original_file_retained"] is True
    assert managed_copy.read_bytes() == b"pdf bytes"
    refreshed = client.get(f"/api/batches/{batch_id}/progress").json()
    assert refreshed["sources"] == []
    with sqlite3.connect(db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 0


def test_chat_preserves_verified_citations_and_batch_scope(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        api,
        "get_batch_status",
        lambda batch_id, _db: {"batch_id": batch_id},
    )
    captured: dict[str, object] = {}

    def fake_answer(
        question: str,
        batch_id: str,
        _index_path: Path,
        **kwargs: object,
    ) -> AnswerResult:
        captured.update(question=question, batch_id=batch_id, **kwargs)
        return AnswerResult(
            "Retention is 30 days.",
            (
                Citation(
                    "Retention is 30 days.",
                    "policy.docx",
                    1,
                    "chunk-1",
                    "30 days",
                ),
            ),
            ("chunk-1",),
        )

    monkeypatch.setattr(api, "answer_batch_query", fake_answer)
    client = TestClient(
        api.create_app(
            tmp_path / "state.sqlite",
            tmp_path / "index",
            tmp_path / "uploads",
        )
    )

    response = client.post(
        "/api/batches/batch-1/chat",
        json={"question": "How long?", "candidate_limit": 5},
    )

    assert response.status_code == 200
    assert response.json()["citations"][0]["page"] == 1
    assert captured == {
        "question": "How long?",
        "batch_id": "batch-1",
        "candidate_limit": 5,
        "rerank": True,
    }


def test_chat_returns_not_found_for_unknown_batch(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(api, "get_batch_status", lambda *_args: None)
    client = TestClient(
        api.create_app(
            tmp_path / "state.sqlite",
            tmp_path / "index",
            tmp_path / "uploads",
        )
    )

    response = client.post("/api/batches/missing/chat", json={"question": "question"})

    assert response.status_code == 404


def test_api_rejects_cross_origin_mutations(tmp_path: Path) -> None:
    client = TestClient(
        api.create_app(
            tmp_path / "state.sqlite",
            tmp_path / "index",
            tmp_path / "uploads",
        )
    )

    response = client.post(
        "/api/batches/missing/chat",
        headers={"Origin": "https://untrusted.example"},
        json={"question": "question"},
    )

    assert response.status_code == 403


def test_home_page_has_picker_and_drag_drop_chat() -> None:
    client = TestClient(api.create_app())

    response = client.get("/")

    assert response.status_code == 200
    assert 'type="file"' in response.text
    assert "dataTransfer.files" in response.text
    assert "/api/batches" in response.text
    assert ".docx" in response.text
    assert 'id="source-list"' in response.text
    assert 'id="chat-form"' in response.text
    assert "function typeAnswer(target, text)" in response.text
    assert "prefers-reduced-motion: reduce" in response.text
    assert "if (event.target !== picker) picker.click();" in response.text
    assert "requestSubmit()" in response.text
    assert "/progress" in response.text
    assert 'remove.title = "Remove source from this notebook"' in response.text
    assert "rough estimate" in response.text


def test_batch_job_manager_evicts_completed_jobs_before_active() -> None:
    from documind.api.jobs import BatchJobManager

    manager = BatchJobManager(max_jobs=3)
    manager.register("b1", total_files=1)
    manager.set_stage("b1", "completed")
    manager.register("b2", total_files=1)
    manager.set_stage("b2", "parsing")
    manager.register("b3", total_files=1)
    manager.set_stage("b3", "failed")
    manager.register("b4", total_files=1)

    assert len(manager) == 3
    assert manager.snapshot("b1") is None
    assert manager.snapshot("b2") is not None
    assert manager.snapshot("b3") is not None
    assert manager.snapshot("b4") is not None

    manager.register("b5", total_files=1)
    assert len(manager) == 3
    assert manager.snapshot("b3") is None
    assert manager.snapshot("b2") is not None

