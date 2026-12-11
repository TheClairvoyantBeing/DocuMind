"""Deterministic layout-aware text chunking with source provenance."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Any

from documind.ingestion.parser import BoundingBox, ParsedPage


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    batch_id: str
    page_number: int
    block_index: int
    chunk_index: int
    text: str
    block_type: str
    parser_tier: str
    bbox: BoundingBox | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


def _stable_chunk_id(
    doc_id: str,
    page_number: int,
    block_index: int,
    chunk_index: int,
    text: str,
) -> str:
    source = "\0".join(
        (doc_id, str(page_number), str(block_index), str(chunk_index), text)
    )
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return f"chunk_{digest[:32]}"


def _split_text(text: str, max_characters: int, overlap_characters: int) -> list[str]:
    if not text.strip():
        return []
    if len(text) <= max_characters:
        return [text.strip()]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_characters, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + max_characters // 2, end)
            if boundary > start:
                end = boundary

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(text):
            break

        next_start = max(start + 1, end - overlap_characters)
        whitespace = text.find(" ", next_start, end)
        if whitespace >= 0:
            next_start = whitespace + 1
        start = next_start
    return chunks


def chunk_pages(
    pages: tuple[ParsedPage, ...] | list[ParsedPage],
    *,
    doc_id: str,
    batch_id: str,
    max_characters: int = 1200,
    overlap_characters: int = 120,
) -> list[TextChunk]:
    """Split blocks without crossing pages and retain their original bbox and type."""
    if not doc_id.strip():
        raise ValueError("doc_id must not be empty")
    if not batch_id.strip():
        raise ValueError("batch_id must not be empty")
    if max_characters < 1:
        raise ValueError("max_characters must be at least one")
    if overlap_characters < 0 or overlap_characters >= max_characters:
        raise ValueError("overlap_characters must be non-negative and smaller than max_characters")

    chunks: list[TextChunk] = []
    seen_pages: set[int] = set()
    for page in pages:
        if page.page_number < 1:
            raise ValueError("page_number must be one-based")
        if page.page_number in seen_pages:
            raise ValueError(f"duplicate page number: {page.page_number}")
        seen_pages.add(page.page_number)

        for block_index, block in enumerate(page.blocks):
            block_chunks = _split_text(block.text, max_characters, overlap_characters)
            for chunk_index, text in enumerate(block_chunks):
                chunks.append(
                    TextChunk(
                        chunk_id=_stable_chunk_id(
                            doc_id,
                            page.page_number,
                            block_index,
                            chunk_index,
                            text,
                        ),
                        doc_id=doc_id,
                        batch_id=batch_id,
                        page_number=page.page_number,
                        block_index=block_index,
                        chunk_index=chunk_index,
                        text=text,
                        block_type=block.label,
                        parser_tier=page.parser_tier,
                        bbox=block.bbox,
                    )
                )
    return chunks


def normalize_for_coverage(text: str) -> str:
    """Normalize whitespace for deterministic source-span coverage checks."""
    return re.sub(r"\s+", " ", text).strip()
