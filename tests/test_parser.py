from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documind.ingestion import parser
from documind.ingestion.parser import (
    BoundingBox,
    ParsedBlock,
    ParsedPage,
    parse_docx,
    parse_pdf,
)


class FakePage:
    def __init__(self, text: str) -> None:
        self.text = text

    def extract_text(self) -> str:
        return self.text


class FakeReader:
    def __init__(self, pages: list[FakePage]) -> None:
        self.pages = pages


def test_native_text_skips_docling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        parser,
        "PdfReader",
        lambda *_args, **_kwargs: FakeReader([FakePage("Native text")]),
    )

    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Docling should not run for pages with native text")

    monkeypatch.setattr(parser, "_parse_with_docling", fail_if_called)

    result = parse_pdf(tmp_path / "native.pdf")

    assert len(result) == 1
    assert result[0].parser_tier == "tier0_native"
    assert result[0].text == "Native text"
    assert result[0].blocks[0].bbox is None


def test_page_range_preserves_original_page_numbers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        parser,
        "PdfReader",
        lambda *_args, **_kwargs: FakeReader(
            [FakePage("Page one"), FakePage("Page two"), FakePage("Page three")]
        ),
    )

    result = parse_pdf(tmp_path / "pages.pdf", page_range=(2, 2))

    assert len(result) == 1
    assert result[0].page_number == 2
    assert result[0].text == "Page two"


def test_page_range_checkpoints_scanned_pages_with_original_page_numbers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        parser,
        "PdfReader",
        lambda *_args, **_kwargs: FakeReader(
            [FakePage("Page one"), FakePage(""), FakePage("")]
        ),
    )
    monkeypatch.setattr(
        parser,
        "_parse_with_docling_pages",
        lambda _source, _workers, numbers: iter(
            ParsedPage(number, "tier1_docling", None, ()) for number in numbers
        ),
    )
    pages_seen: list[int] = []
    stages: list[str] = []
    page_counts: list[int] = []

    result = parse_pdf(
        tmp_path / "scanned.pdf",
        page_range=(3, 3),
        on_page=lambda page: pages_seen.append(page.page_number),
        on_page_count=page_counts.append,
        on_stage=stages.append,
    )

    assert [page.page_number for page in result] == [3]
    assert pages_seen == [3]
    assert page_counts == [3]
    assert stages == ["ocr"]


def test_real_native_pdf_uses_pypdf_without_docling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): font_ref}
            )
        }
    )
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 72 120 Td (Native PDF text) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    pdf_path = tmp_path / "native.pdf"
    with pdf_path.open("wb") as file:
        writer.write(file)

    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Docling should not run for pages with native text")

    monkeypatch.setattr(parser, "_parse_with_docling", fail_if_called)

    result = parse_pdf(pdf_path)

    assert len(result) == 1
    assert result[0].parser_tier == "tier0_native"
    assert result[0].text == "Native PDF text"


def test_only_empty_pages_use_docling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        parser,
        "PdfReader",
        lambda *_args, **_kwargs: FakeReader([FakePage("Native text"), FakePage("")]),
    )
    docling_result = [
        ParsedBlock(
            text="Scanned page text",
            label="paragraph",
            bbox=BoundingBox(1.0, 2.0, 3.0, 4.0, "BOTTOMLEFT"),
        )
    ]
    called: list[tuple[Path, int]] = []

    def fake_docling(
        source: Path,
        workers: int,
        page_range: tuple[int, int] | None = None,
    ) -> dict[int, list[ParsedBlock]]:
        called.append((source, workers))
        assert page_range is None
        return {2: docling_result}

    monkeypatch.setattr(parser, "_parse_with_docling", fake_docling)

    result = parse_pdf(tmp_path / "mixed.pdf", max_cpu_workers=2)

    assert called == [(tmp_path / "mixed.pdf", 2)]
    assert [page.parser_tier for page in result] == ["tier0_native", "tier1_docling"]
    assert result[1].text == "Scanned page text"
    assert cast(BoundingBox, result[1].blocks[0].bbox).coordinate_origin == "BOTTOMLEFT"


def test_docling_output_preserves_page_bbox_and_tables() -> None:
    pages = parser._blocks_by_page(
        {
            "texts": [
                {
                    "text": "Page text",
                    "label": "paragraph",
                    "prov": [
                        {
                            "page_no": 3,
                            "bbox": {
                                "l": 1,
                                "t": 2,
                                "r": 30,
                                "b": 40,
                                "coord_origin": "BOTTOMLEFT",
                            },
                        }
                    ],
                }
            ],
            "tables": [
                {
                    "data": {"rows": [["A", "B"]]},
                    "prov": [{"page_no": 3}],
                }
            ],
        }
    )

    assert pages[3][0].text == "Page text"
    assert pages[3][0].bbox == BoundingBox(1.0, 2.0, 30.0, 40.0, "BOTTOMLEFT")
    assert '"rows"' in pages[3][1].text


def test_parser_rejects_more_than_two_workers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="between 1 and 2"):
        parse_pdf(tmp_path / "scan.pdf", max_cpu_workers=3)


def test_parser_rejects_invalid_page_range(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="one-based inclusive"):
        parse_pdf(tmp_path / "scan.pdf", page_range=(0, 2))


def test_docx_preserves_paragraph_table_order_and_marks_logical_page(
    tmp_path: Path,
) -> None:
    from docx import Document

    source = tmp_path / "sample.docx"
    document = Document()
    document.add_paragraph("First paragraph.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Term"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Retention"
    table.cell(1, 1).text = "30 days"
    document.add_paragraph("Final paragraph.")
    document.save(str(source))

    pages = parse_docx(source)

    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert pages[0].parser_tier == "tier0_native"
    assert [block.label for block in pages[0].blocks] == [
        "paragraph",
        "table",
        "paragraph",
    ]
    assert pages[0].text == "First paragraph.\nTerm | Value\nRetention | 30 days\nFinal paragraph."


def test_docx_parser_rejects_other_extensions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not support"):
        parse_docx(tmp_path / "sample.pdf")


def test_docx_parser_rejects_empty_document(tmp_path: Path) -> None:
    from docx import Document

    source = tmp_path / "empty.docx"
    Document().save(str(source))

    with pytest.raises(ValueError, match="no extractable text"):
        parse_docx(source)
