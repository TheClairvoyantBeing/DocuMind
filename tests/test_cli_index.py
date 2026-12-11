from __future__ import annotations

import json

from documind.cli import main as cli
from documind.indexing.pipeline import IndexBatchResult


def test_index_command_reports_batch_progress(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.setattr(
        cli,
        "index_batch",
        lambda batch_id, db_path, index_path: IndexBatchResult(
            batch_id=batch_id,
            documents_seen=2,
            pages_indexed=4,
            chunks_indexed=7,
        ),
    )

    exit_code = cli.main(
        [
            "index",
            "batch-a",
            "--db",
            str(tmp_path / "checkpoints.sqlite3"),
            "--index-db",
            str(tmp_path / "lance"),
        ]
    )

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out) == {
        "batch_id": "batch-a",
        "documents_seen": 2,
        "pages_indexed": 4,
        "chunks_indexed": 7,
    }
