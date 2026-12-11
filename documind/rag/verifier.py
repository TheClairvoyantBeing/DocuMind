"""Deterministic citation span verifier and refusal policy."""

from __future__ import annotations

import re
from dataclasses import dataclass

REFUSAL_TEXT = "Insufficient evidence in uploaded documents"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass(frozen=True)
class Citation:
    claim: str
    doc_id: str
    page: int
    chunk_id: str
    verbatim_quote: str


def verify_citation_span(citation: Citation, chunk_lookup: dict[str, str]) -> bool:
    """Return True iff the quote exists in the referenced chunk after whitespace normalization."""
    chunk_text = chunk_lookup.get(citation.chunk_id)
    if not chunk_text or not citation.verbatim_quote.strip():
        return False
    return _normalize(citation.verbatim_quote) in _normalize(chunk_text)
