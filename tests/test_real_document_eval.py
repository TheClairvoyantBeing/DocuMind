"""End-to-end multi-page PDF and DOCX evaluation with zero network dependency."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documind.indexing.pipeline import index_batch
from documind.indexing.store import LanceChunkStore
from documind.ingestion.batch import ingest_directory
from documind.rag.answerer import GroundedAnswerer
from documind.rag.retriever import HybridRetriever
from documind.rag.verifier import REFUSAL_TEXT, verify_citation_span

_VECTOR_DIM = 32
_EVAL_BATCH_ID = "real-doc-e2e"


class _HashEmbedder:
    """Deterministic zero-network token-hash embedder for end-to-end tests."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), _VECTOR_DIM), dtype=np.float32)
        for row_index, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.casefold())
            for token in tokens:
                bucket = sum(ord(ch) * (idx + 1) for idx, ch in enumerate(token)) % _VECTOR_DIM
                vectors[row_index, bucket] += 1.0
            norm = float(np.linalg.norm(vectors[row_index]))
            if norm > 0:
                vectors[row_index] /= norm
            else:
                vectors[row_index, 0] = 1.0
        return vectors


def _pdf_literal(text: str) -> bytes:
    encoded = text.encode("cp1252", errors="replace")
    escaped = encoded.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
    return b"(" + escaped + b")"


def _create_multipage_pdf(path: Path) -> None:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    pages = (
        (
            "Vendor Service Agreement - Page 1",
            "Invoice payment terms are Net 30 calendar days from receipt.",
        ),
        (
            "Vendor Service Agreement - Page 2",
            "Priority one incidents require acknowledgement within 4 business hours.",
        ),
        (
            "Vendor Service Agreement - Page 3",
            "Termination requires 60 days written notice before the renewal date.",
        ),
    )
    for lines in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        commands = [b"BT /F1 12 Tf"]
        for line_idx, line in enumerate(lines):
            y_pos = 730 - line_idx * 32
            commands.extend(
                [
                    b"1 0 0 1 54 " + str(y_pos).encode("ascii") + b" Tm",
                    _pdf_literal(line) + b" Tj",
                ]
            )
        commands.append(b"ET")
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(commands))
        page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as target:
        writer.write(target)


def _create_docx_fixture(path: Path) -> None:
    document = Document()
    document.add_paragraph(
        "Security Retention Policy: audit logs are retained for 180 days."
    )
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Control"
    table.cell(0, 1).text = "Requirement"
    table.cell(1, 0).text = "Encryption"
    table.cell(1, 1).text = "AES-256 at rest"
    document.save(str(path))


def _make_extractive_completion(keyword_quotes: dict[str, str]):
    def _complete(**kwargs: object) -> dict[str, object]:
        messages = kwargs["messages"]
        assert isinstance(messages, list)
        user_content = str(messages[1]["content"])
        payload = json.loads(user_content.split("\n", maxsplit=1)[1])
        question = str(payload["question"]).casefold()
        evidence = payload["retrieved_evidence"]
        for keyword, quote in keyword_quotes.items():
            if keyword not in question:
                continue
            for item in evidence:
                if quote in item["text"]:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "claims": [
                                                {
                                                    "claim": f"Verified: {quote}",
                                                    "chunk_id": item["chunk_id"],
                                                    "verbatim_quote": quote,
                                                }
                                            ]
                                        }
                                    )
                                }
                            }
                        ]
                    }
        return {"choices": [{"message": {"content": '{"claims": []}'}}]}

    return _complete


def test_real_multipage_pdf_and_docx_end_to_end_eval(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    _create_multipage_pdf(source_dir / "vendor_agreement.pdf")
    _create_docx_fixture(source_dir / "security_policy.docx")

    sqlite_path = tmp_path / "checkpoints.sqlite3"
    lance_path = tmp_path / "lancedb"
    embedder = _HashEmbedder()

    ingestion = ingest_directory(
        source_dir,
        sqlite_path,
        batch_id=_EVAL_BATCH_ID,
        max_cpu_workers=1,
    )
    assert ingestion.status == "completed"
    assert ingestion.files_processed == 2
    assert ingestion.files_failed == 0
    assert ingestion.pages_parsed == 4  # 3 PDF pages + 1 logical DOCX page

    indexing = index_batch(
        _EVAL_BATCH_ID,
        sqlite_path,
        lance_path,
        embedder=embedder,
        vector_dimension=_VECTOR_DIM,
    )
    assert indexing.documents_seen == 2
    assert indexing.pages_indexed == 4
    assert indexing.chunks_indexed >= 4

    store = LanceChunkStore(lance_path, vector_dimension=_VECTOR_DIM)
    chunk_lookup = {
        str(row["chunk_id"]): str(row["text"])
        for row in store.table.to_arrow().to_pylist()
    }
    answerer = GroundedAnswerer(
        HybridRetriever(store, embedder),
        completion_fn=_make_extractive_completion(
            {
                "payment": "Net 30 calendar days",
                "incident": "4 business hours",
                "termination": "60 days written notice",
                "retention": "retained for 180 days",
                "encryption": "AES-256 at rest",
            }
        ),
        evidence_limit=4,
    )

    answerable = [
        ("What are the invoice payment terms?", 1, "Net 30 calendar days"),
        ("What is the priority one incident target?", 2, "4 business hours"),
        ("How much termination notice is required?", 3, "60 days written notice"),
        ("What is the security retention period for audit logs?", 1, "retained for 180 days"),
        ("What encryption control requirement applies?", 1, "AES-256 at rest"),
    ]
    for question, expected_page, expected_quote in answerable:
        result = answerer.answer(question, batch_id=_EVAL_BATCH_ID, candidate_limit=6)
        assert len(result.citations) == 1, f"Missing citation for: {question}"
        citation = result.citations[0]
        assert citation.page == expected_page
        assert expected_quote in citation.verbatim_quote
        assert verify_citation_span(citation, chunk_lookup)

    unanswerable = "What is the CEO's private home address?"
    refusal = answerer.answer(unanswerable, batch_id=_EVAL_BATCH_ID, candidate_limit=6)
    assert refusal.answer == REFUSAL_TEXT
    assert refusal.citations == ()
