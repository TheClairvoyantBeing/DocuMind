from __future__ import annotations

import pytest

from documind.indexing.chunker import _split_text, chunk_pages, normalize_for_coverage
from documind.ingestion.parser import BoundingBox, ParsedBlock, ParsedPage, ParserTier


def _page(
    page_number: int,
    blocks: tuple[ParsedBlock, ...],
    tier: ParserTier = "tier1_docling",
) -> ParsedPage:
    return ParsedPage(
        page_number=page_number,
        parser_tier=tier,
        confidence=None,
        blocks=blocks,
    )


def test_short_blocks_preserve_metadata_and_round_trip() -> None:
    bbox = BoundingBox(10, 20, 200, 80, "BOTTOMLEFT")
    page = _page(
        3,
        (ParsedBlock("Quarterly revenue: 1200 credits", "table", bbox),),
    )

    chunks = chunk_pages([page], doc_id="doc-a", batch_id="batch-a")

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.text == "Quarterly revenue: 1200 credits"
    assert chunk.page_number == 3
    assert chunk.doc_id == "doc-a"
    assert chunk.batch_id == "batch-a"
    assert chunk.block_type == "table"
    assert chunk.parser_tier == "tier1_docling"
    assert chunk.bbox == bbox
    assert chunk.to_dict()["bbox"] == {
        "left": 10,
        "top": 20,
        "right": 200,
        "bottom": 80,
        "coordinate_origin": "BOTTOMLEFT",
    }


def test_long_blocks_are_bounded_and_cover_source_spans() -> None:
    text = " ".join(
        f"fact-{index:03d}-alpha beta gamma delta" for index in range(80)
    )
    chunks = chunk_pages(
        [_page(1, (ParsedBlock(text, "paragraph", None),))],
        doc_id="doc-long",
        batch_id="batch-long",
        max_characters=120,
        overlap_characters=20,
    )

    normalized_original = normalize_for_coverage(text)
    normalized_chunks = [normalize_for_coverage(chunk.text) for chunk in chunks]

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 120 for chunk in chunks)
    assert all(
        token in " ".join(normalized_chunks)
        for token in normalized_original.split()
    )
    assert chunks[0].text.startswith("fact-000")
    assert chunks[-1].text.endswith("delta")


def test_chunks_do_not_cross_pages_or_blocks() -> None:
    pages = [
        _page(1, (ParsedBlock("First page fact.", "paragraph", None),)),
        _page(2, (ParsedBlock("Second page fact.", "table", None),)),
    ]

    chunks = chunk_pages(pages, doc_id="doc-pages", batch_id="batch-pages")

    assert [(chunk.page_number, chunk.block_type) for chunk in chunks] == [
        (1, "paragraph"),
        (2, "table"),
    ]
    assert "Second" not in chunks[0].text
    assert "First" not in chunks[1].text


def test_chunk_ids_are_stable_and_content_sensitive() -> None:
    page = _page(1, (ParsedBlock("Stable source sentence.", "paragraph", None),))

    first = chunk_pages([page], doc_id="doc-stable", batch_id="batch")[0]
    second = chunk_pages([page], doc_id="doc-stable", batch_id="batch")[0]
    other_document = chunk_pages([page], doc_id="doc-other", batch_id="batch")[0]

    assert first.chunk_id == second.chunk_id
    assert first.chunk_id != other_document.chunk_id


def test_chunker_rejects_invalid_configuration() -> None:
    page = [_page(1, (ParsedBlock("text", "paragraph", None),))]
    with pytest.raises(ValueError, match="max_characters"):
        chunk_pages(page, doc_id="doc", batch_id="batch", max_characters=0)
    with pytest.raises(ValueError, match="overlap_characters"):
        chunk_pages(
            page,
            doc_id="doc",
            batch_id="batch",
            max_characters=20,
            overlap_characters=20,
        )
    with pytest.raises(ValueError, match="doc_id"):
        chunk_pages(page, doc_id="", batch_id="batch")
    with pytest.raises(ValueError, match="batch_id"):
        chunk_pages(page, doc_id="doc", batch_id="")


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-5, 0),
        (10, -1),
        (10, 10),
        (10, 15),
        (True, 0),
        (10, True),
    ],
)
def test_split_text_and_chunk_pages_reject_invalid_bounds(
    chunk_size: int, overlap: int
) -> None:
    page = [_page(1, (ParsedBlock("alpha beta gamma delta", "paragraph", None),))]
    with pytest.raises(ValueError):
        _split_text("alpha beta gamma delta", chunk_size, overlap)
    with pytest.raises(ValueError):
        chunk_pages(
            page,
            doc_id="doc",
            batch_id="batch",
            max_characters=chunk_size,
            overlap_characters=overlap,
        )


def test_split_text_handles_unbreakable_long_token_within_ceiling() -> None:
    text = "x" * 150
    chunks = _split_text(text, max_characters=10, overlap_characters=9)
    assert chunks
    assert all(len(chunk) <= 10 for chunk in chunks)

