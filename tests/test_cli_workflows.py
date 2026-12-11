from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from docx import Document

from documind.cli import main as cli
from documind.indexing.embeddings import EMBEDDING_DIMENSION
from documind.indexing.pipeline import index_batch
from documind.indexing.store import LanceChunkStore
from documind.ingestion.batch import get_batch_status, ingest_directory
from documind.rag.answerer import AnswerResult, GroundedAnswerer
from documind.rag.retriever import HybridRetriever
from documind.rag.verifier import Citation


def _result() -> AnswerResult:
    return AnswerResult(
        answer="Retention is 30 days. [policy.docx, p. 1]",
        citations=(
            Citation(
                claim="Retention is 30 days.",
                doc_id="policy.docx",
                page=1,
                chunk_id="chunk-1",
                verbatim_quote="30 days",
            ),
        ),
        retrieved_chunk_ids=("chunk-1",),
    )


class _FixedEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


def test_query_command_emits_structured_answer(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "get_batch_status", lambda *_args: {"batch_id": "batch-1"})
    monkeypatch.setattr(cli, "answer_batch_query", lambda *_args, **_kwargs: _result())

    exit_code = cli.main(
        [
            "query",
            "batch-1",
            "How long is retention?",
            "--db",
            str(tmp_path / "state.sqlite"),
        ]
    )

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["answer"].startswith("Retention is 30 days.")
    assert output["citations"][0]["doc_id"] == "policy.docx"
    assert output["retrieved_chunk_ids"] == ["chunk-1"]


def test_export_json_and_csv_preserve_citations(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "get_batch_status", lambda *_args: {"batch_id": "batch-1"})
    monkeypatch.setattr(cli, "answer_batch_query", lambda *_args, **_kwargs: _result())
    json_output = tmp_path / "nested" / "answer.json"
    csv_output = tmp_path / "answer.csv"

    assert cli.main(
        [
            "export",
            "batch-1",
            "How long?",
            str(json_output),
            "--format",
            "json",
        ]
    ) == 0
    assert cli.main(
        [
            "export",
            "batch-1",
            "How long?",
            str(csv_output),
            "--format",
            "csv",
        ]
    ) == 0

    assert json.loads(json_output.read_text(encoding="utf-8"))["citations"][0][
        "verbatim_quote"
    ] == "30 days"
    with csv_output.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 1
    assert rows[0]["doc_id"] == "policy.docx"
    assert rows[0]["verbatim_quote"] == "30 days"
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_delete_command_deletes_batch_and_index(monkeypatch, capsys, tmp_path: Path) -> None:
    calls: list[tuple[str, Path, Path]] = []

    def fake_delete(batch_id: str, db_path: Path, index_path: Path) -> None:
        calls.append((batch_id, db_path, index_path))

    monkeypatch.setattr(cli, "delete_indexed_batch", fake_delete)
    database = tmp_path / "state.sqlite"
    index = tmp_path / "index"

    assert cli.main(
        ["delete", "batch-1", "--db", str(database), "--index-db", str(index)]
    ) == 0

    assert calls == [("batch-1", database, index)]
    assert json.loads(capsys.readouterr().out) == {"batch_id": "batch-1", "deleted": True}


def test_query_reports_missing_batch_without_running_answerer(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "get_batch_status", lambda *_args: None)
    monkeypatch.setattr(
        cli,
        "answer_batch_query",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not query")),
    )

    exit_code = cli.main(
        ["query", "missing", "question", "--db", str(tmp_path / "state.sqlite")]
    )

    assert exit_code == 1
    assert "Batch not found" in capsys.readouterr().err


def test_docx_ingest_query_export_and_delete_workflow(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    question = "How long are records retained?"
    documents = tmp_path / "documents"
    documents.mkdir()
    source = documents / "retention.docx"
    document = Document()
    document.add_paragraph("Records are retained for 30 days.")
    document.save(str(source))
    database = tmp_path / "state.sqlite"
    index = tmp_path / "index"

    ingestion = ingest_directory(documents, database, batch_id="workflow")
    assert ingestion.files_processed == 1
    index_batch("workflow", database, index, embedder=_FixedEmbedder())

    def local_test_answer(
        prompt: str,
        batch_id: str,
        index_path: Path,
        **_kwargs: object,
    ) -> AnswerResult:
        retriever = HybridRetriever(
            LanceChunkStore(index_path),
            _FixedEmbedder(),
        )
        candidates = retriever.retrieve(prompt, batch_id=batch_id)
        assert candidates
        response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "claims": [
                                    {
                                        "claim": "Records are retained for 30 days.",
                                        "chunk_id": candidates[0]["chunk_id"],
                                        "verbatim_quote": "30 days",
                                    }
                                ]
                            }
                        )
                    }
                }
            ]
        }
        return GroundedAnswerer(
            retriever,
            completion_fn=lambda **_completion_kwargs: response,
        ).answer(prompt, batch_id=batch_id)

    monkeypatch.setattr(cli, "answer_batch_query", local_test_answer)
    assert cli.main(
        [
            "query",
            "workflow",
            question,
            "--db",
            str(database),
            "--index-db",
            str(index),
        ]
    ) == 0
    query_output = json.loads(capsys.readouterr().out)
    assert query_output["citations"][0]["verbatim_quote"] == "30 days"
    assert query_output["citations"][0]["page"] == 1

    output = tmp_path / "answer.json"
    assert cli.main(
        [
            "export",
            "workflow",
            question,
            str(output),
            "--format",
            "json",
            "--db",
            str(database),
            "--index-db",
            str(index),
        ]
    ) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["citations"][0][
        "verbatim_quote"
    ] == "30 days"
    capsys.readouterr()

    assert cli.main(
        ["delete", "workflow", "--db", str(database), "--index-db", str(index)]
    ) == 0
    assert get_batch_status("workflow", database) is None
    assert LanceChunkStore(index).table.count_rows() == 0
