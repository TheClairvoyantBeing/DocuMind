"""DocuMind command-line interface."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from documind.indexing.pipeline import delete_indexed_batch, index_batch
from documind.ingestion.batch import get_batch_status, ingest_directory
from documind.rag.service import answer_batch_query

DEFAULT_DB_PATH = Path(".documind_data") / "documind.sqlite3"
DEFAULT_INDEX_PATH = Path(".documind_data") / "lancedb"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="documind")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="Ingest PDF and DOCX files from a directory.")
    ingest.add_argument("source_dir", type=Path)
    ingest.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    ingest.add_argument("--batch-id")
    ingest.add_argument("--workers", type=int, default=1)

    status = commands.add_parser("status", help="Show the status of an ingestion batch.")
    status.add_argument("batch_id")
    status.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)

    index = commands.add_parser("index", help="Embed and index parsed pages from a batch.")
    index.add_argument("batch_id")
    index.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    index.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_PATH)

    query = commands.add_parser("query", help="Ask a grounded question about one batch.")
    query.add_argument("batch_id")
    query.add_argument("question")
    query.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    query.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_PATH)
    query.add_argument("--candidates", type=int, default=8)
    query.add_argument(
        "--no-rerank",
        dest="rerank",
        action="store_false",
        default=True,
        help="Skip the default CPU ONNX evidence reranker.",
    )

    delete = commands.add_parser("delete", help="Delete a batch and its indexed chunks.")
    delete.add_argument("batch_id")
    delete.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    delete.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_PATH)

    export = commands.add_parser("export", help="Export a grounded answer as JSON or CSV.")
    export.add_argument("batch_id")
    export.add_argument("question")
    export.add_argument("output", type=Path)
    export.add_argument("--format", choices=("json", "csv"), required=True)
    export.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    export.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_PATH)
    export.add_argument("--candidates", type=int, default=8)
    export.add_argument(
        "--no-rerank",
        dest="rerank",
        action="store_false",
        default=True,
        help="Skip the default CPU ONNX evidence reranker.",
    )

    serve = commands.add_parser("serve", help="Start the local browser upload and chat UI.")
    serve.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    serve.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_PATH)
    serve.add_argument("--uploads-dir", type=Path, default=Path(".documind_data") / "uploads")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    if args.command == "ingest":
        if not 1 <= args.workers <= 2:
            _build_parser().error("--workers must be between 1 and 2")
        result = ingest_directory(
            args.source_dir,
            args.db,
            batch_id=args.batch_id,
            max_cpu_workers=args.workers,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 1 if result.files_failed else 0

    if args.command == "index":
        index_result = index_batch(args.batch_id, args.db, args.index_db)
        print(json.dumps(asdict(index_result), indent=2))
        return 0

    if args.command == "delete":
        delete_indexed_batch(args.batch_id, args.db, args.index_db)
        print(json.dumps({"batch_id": args.batch_id, "deleted": True}))
        return 0

    if args.command in {"query", "export"}:
        batch = get_batch_status(args.batch_id, args.db)
        if batch is None:
            print(json.dumps({"error": f"Batch not found: {args.batch_id}"}), file=sys.stderr)
            return 1
        if not 1 <= args.candidates <= 50:
            _build_parser().error("--candidates must be between 1 and 50")
        answer_result = answer_batch_query(
            args.question,
            args.batch_id,
            args.index_db,
            candidate_limit=args.candidates,
            rerank=args.rerank,
        )
        export_data = {
            "batch_id": args.batch_id,
            "question": args.question,
            "answer": answer_result.answer,
            "retrieved_chunk_ids": list(answer_result.retrieved_chunk_ids),
            "citations": [asdict(citation) for citation in answer_result.citations],
        }
        if args.command == "query":
            print(json.dumps(export_data, ensure_ascii=False, indent=2))
            return 0
        _write_export(args.output, args.format, export_data)
        print(json.dumps({"output": str(args.output), "format": args.format}))
        return 0

    if args.command == "serve":
        if not 1 <= args.port <= 65535:
            _build_parser().error("--port must be between 1 and 65535")
        import uvicorn

        from documind.api.app import create_app

        uvicorn.run(
            create_app(args.db, args.index_db, args.uploads_dir),
            host="127.0.0.1",
            port=args.port,
            log_level="info",
        )
        return 0

    batch = get_batch_status(args.batch_id, args.db)
    if batch is None:
        print(json.dumps({"error": f"Batch not found: {args.batch_id}"}), file=sys.stderr)
        return 1
    print(json.dumps(batch, indent=2))
    return 0


def _write_export(
    output_path: Path,
    file_format: str,
    data: dict[str, object],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if file_format == "json":
        output_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return
    if file_format != "csv":
        raise ValueError(f"Unsupported export format: {file_format}")

    citations = data["citations"]
    if not isinstance(citations, list):
        raise ValueError("Answer export citations must be a list")
    fieldnames = [
        "batch_id",
        "question",
        "answer",
        "retrieved_chunk_ids",
        "claim",
        "doc_id",
        "page",
        "chunk_id",
        "verbatim_quote",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        citation_rows = citations or [{}]
        for citation in citation_rows:
            if not isinstance(citation, dict):
                raise ValueError("Answer export contains invalid citation data")
            writer.writerow(
                {
                    "batch_id": data["batch_id"],
                    "question": data["question"],
                    "answer": data["answer"],
                    "retrieved_chunk_ids": json.dumps(data["retrieved_chunk_ids"]),
                    **citation,
                }
            )


def app() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    app()
