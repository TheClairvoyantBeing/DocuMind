"""CPU-first PDF and DOCX parsing with lazy Docling fallback."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pypdf import PdfReader

ParserTier = Literal["tier0_native", "tier1_docling"]


@dataclass(frozen=True)
class BoundingBox:
    left: float
    top: float
    right: float
    bottom: float
    coordinate_origin: str | None = None


@dataclass(frozen=True)
class ParsedBlock:
    text: str
    label: str
    bbox: BoundingBox | None


@dataclass(frozen=True)
class ParsedPage:
    page_number: int
    parser_tier: ParserTier
    confidence: float | None
    blocks: tuple[ParsedBlock, ...]

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks if block.text.strip())

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))


def parse_pdf(
    file_path: str | Path,
    *,
    max_cpu_workers: int = 1,
    page_range: tuple[int, int] | None = None,
    on_page: Callable[[ParsedPage], None] | None = None,
    on_page_count: Callable[[int], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
    stream_pages: bool = False,
) -> tuple[ParsedPage, ...]:
    """Extract native PDF text first; send only pages without text through Docling."""
    if not 1 <= max_cpu_workers <= 2:
        raise ValueError("max_cpu_workers must be between 1 and 2")
    if page_range is not None and (page_range[0] < 1 or page_range[1] < page_range[0]):
        raise ValueError("page_range must be a one-based inclusive range")
    if stream_pages and on_page is None:
        raise ValueError("stream_pages requires an on_page callback")

    source = Path(file_path)
    if source.suffix.lower() != ".pdf":
        raise ValueError(f"PDF parser does not support {source.suffix or 'extensionless'} files")

    reader = PdfReader(str(source), strict=False)
    if on_page_count is not None:
        on_page_count(len(reader.pages))
    parsed_pages: dict[int, ParsedPage | None] = {}
    pages_requiring_docling: set[int] = set()

    for page_number, page in enumerate(reader.pages, start=1):
        if page_range is not None and not page_range[0] <= page_number <= page_range[1]:
            continue
        text = page.extract_text() or ""
        if text.strip():
            parsed_page = ParsedPage(
                page_number=page_number,
                parser_tier="tier0_native",
                confidence=1.0,
                blocks=(ParsedBlock(text=text.strip(), label="text", bbox=None),),
            )
            if on_page is not None:
                on_page(parsed_page)
            if not stream_pages:
                parsed_pages[page_number] = parsed_page
        else:
            pages_requiring_docling.add(page_number)
            if not stream_pages:
                parsed_pages[page_number] = None

    if not pages_requiring_docling:
        if stream_pages:
            return ()
        return tuple(
            page for page in parsed_pages.values() if page is not None
        )

    if on_stage is not None:
        on_stage("ocr")
    if on_page is None:
        docling_pages = _parse_with_docling(source, max_cpu_workers, page_range)
        for page_number in pages_requiring_docling:
            parsed_pages[page_number] = ParsedPage(
                page_number=page_number,
                parser_tier="tier1_docling",
                confidence=None,
                blocks=tuple(docling_pages.get(page_number, ())),
            )
    else:
        for parsed_page in _parse_with_docling_pages(
            source,
            max_cpu_workers,
            sorted(pages_requiring_docling),
        ):
            on_page(parsed_page)
            if not stream_pages:
                parsed_pages[parsed_page.page_number] = parsed_page

    if stream_pages:
        return ()
    return tuple(
        page
        for page_number, page in sorted(parsed_pages.items())
        if page is not None
    )


def parse_docx(
    file_path: str | Path,
    *,
    on_page: Callable[[ParsedPage], None] | None = None,
    on_page_count: Callable[[int], None] | None = None,
) -> tuple[ParsedPage, ...]:
    """Extract DOCX paragraphs and tables in document order as logical page one.

    DOCX automatic pagination depends on the renderer and installed fonts; this
    parser preserves document structure without claiming unstable physical pages.
    Explicit page layout can be added later with a pinned rendering path.
    """
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    source = Path(file_path)
    if source.suffix.lower() != ".docx":
        raise ValueError(
            f"DOCX parser does not support {source.suffix or 'extensionless'} files"
        )

    if on_page_count is not None:
        on_page_count(1)
    document = Document(str(source))
    blocks: list[ParsedBlock] = []
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if text:
                blocks.append(ParsedBlock(text=text, label="paragraph", bbox=None))
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            rows = [
                " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells)
                for row in table.rows
            ]
            table_text = "\n".join(row for row in rows if row.strip(" |"))
            if table_text:
                blocks.append(ParsedBlock(text=table_text, label="table", bbox=None))

    if not blocks:
        raise ValueError(f"DOCX contains no extractable text: {source.name}")
    page = ParsedPage(
        page_number=1,
        parser_tier="tier0_native",
        confidence=1.0,
        blocks=tuple(blocks),
    )
    if on_page is not None:
        on_page(page)
    return (page,)


def _parse_with_docling(
    source: Path,
    max_cpu_workers: int,
    page_range: tuple[int, int] | None = None,
) -> dict[int, list[ParsedBlock]]:
    converter = _create_docling_converter(max_cpu_workers)
    conversion = (
        converter.convert(source)
        if page_range is None
        else converter.convert(source, page_range=page_range)
    )
    document = conversion.document.export_to_dict()
    return _blocks_by_page(document)


def _parse_with_docling_pages(
    source: Path,
    max_cpu_workers: int,
    page_numbers: list[int],
) -> Iterator[ParsedPage]:
    converter = _create_docling_converter(max_cpu_workers)
    for page_number in page_numbers:
        conversion = converter.convert(source, page_range=(page_number, page_number))
        page_blocks = _blocks_by_page(conversion.document.export_to_dict())
        yield ParsedPage(
            page_number=page_number,
            parser_tier="tier1_docling",
            confidence=None,
            blocks=tuple(page_blocks.get(page_number, ())),
        )


def _create_docling_converter(max_cpu_workers: int) -> Any:
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True
    pipeline_options.accelerator_options = AcceleratorOptions(
        num_threads=max_cpu_workers,
        device=AcceleratorDevice.CPU,
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    return converter


def _blocks_by_page(document: dict[str, object]) -> dict[int, list[ParsedBlock]]:
    pages: dict[int, list[ParsedBlock]] = {}
    for collection_name in ("texts", "tables", "key_value_items"):
        records = document.get(collection_name)
        if not isinstance(records, list):
            continue

        for record in records:
            if not isinstance(record, dict):
                continue
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                data = record.get("data")
                if collection_name != "tables" or data is None:
                    continue
                text = json.dumps(data, ensure_ascii=False)

            provenance = record.get("prov")
            if not isinstance(provenance, list):
                continue
            for location in provenance:
                if not isinstance(location, dict):
                    continue
                page_number = location.get("page_no")
                if not isinstance(page_number, int) or page_number < 1:
                    continue
                raw_bbox = location.get("bbox")
                bbox = _parse_bbox(raw_bbox) if isinstance(raw_bbox, dict) else None
                label = record.get("label")
                pages.setdefault(page_number, []).append(
                    ParsedBlock(
                        text=text.strip(),
                        label=label if isinstance(label, str) else collection_name,
                        bbox=bbox,
                    )
                )
    return pages


def _parse_bbox(value: dict[str, object]) -> BoundingBox | None:
    left = value.get("l")
    top = value.get("t")
    right = value.get("r")
    bottom = value.get("b")
    if not (
        isinstance(left, (int, float))
        and isinstance(top, (int, float))
        and isinstance(right, (int, float))
        and isinstance(bottom, (int, float))
    ):
        return None

    origin = value.get("coord_origin")
    return BoundingBox(
        left=float(left),
        top=float(top),
        right=float(right),
        bottom=float(bottom),
        coordinate_origin=origin if isinstance(origin, str) else None,
    )
