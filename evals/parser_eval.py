"""Reproducible parser evaluation using generated, non-sensitive fixtures."""

from __future__ import annotations

import json
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documind.ingestion.parser import parse_docx, parse_pdf

MIN_FACT_RECALL = 1.0
MIN_PAGE_COVERAGE = 1.0
MIN_LAYOUT_METADATA_RATE = 1.0


@dataclass(frozen=True)
class ParserFixture:
    fixture_id: str
    path: Path
    expected_page_count: int
    expected_facts: tuple[tuple[int, str], ...]
    require_bounding_box: bool = False


def _pdf_literal(text: str) -> bytes:
    encoded = text.encode("cp1252", errors="replace")
    escaped = encoded.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
    return b"(" + escaped + b")"


def _write_text_pdf(path: Path, page_lines: tuple[tuple[str, ...], ...]) -> None:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)

    for lines in page_lines:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        commands = [b"BT /F1 14 Tf"]
        for line_number, line in enumerate(lines):
            y_position = 740 - line_number * 36
            commands.extend(
                [
                    b"1 0 0 1 54 " + str(y_position).encode("ascii") + b" Tm",
                    _pdf_literal(line) + b" Tj",
                ]
            )
        commands.append(b"ET")
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(commands))
        page[NameObject("/Contents")] = writer._add_object(stream)

    with path.open("wb") as target:
        writer.write(target)


def _write_scanned_pdf(path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    windows_dir = Path(__import__("os").environ.get("WINDIR", "C:/Windows"))
    font_path = windows_dir / "Fonts" / "arial.ttf"
    font = ImageFont.truetype(str(font_path), 72)
    image = Image.new("RGB", (1800, 900), "white")
    try:
        draw = ImageDraw.Draw(image)
        draw.text((100, 150), "DocuMind Parser Evaluation", fill="black", font=font)
        draw.text((100, 320), "Invoice total: 123.45 dollars", fill="black", font=font)
        image.save(path, "PDF", resolution=200.0)
    finally:
        image.close()


def create_fixtures(directory: Path) -> tuple[ParserFixture, ...]:
    directory.mkdir(parents=True, exist_ok=True)

    from docx import Document

    docx_path = directory / "synthetic_policy.docx"
    docx = Document()
    docx.add_paragraph("Synthetic policy: retention period is 30 days.")
    table = docx.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Control"
    table.cell(0, 1).text = "Requirement"
    table.cell(1, 0).text = "Access"
    table.cell(1, 1).text = "Multi-factor authentication"
    docx.save(str(docx_path))

    digital_path = directory / "synthetic_digital.pdf"
    _write_text_pdf(
        digital_path,
        (
            (
                "Synthetic Agreement - Confidentiality",
                "Retention period: 45 days after contract termination.",
            ),
            ("Synthetic Invoice", "Payment due: 30 calendar days."),
        ),
    )

    layout_path = directory / "synthetic_layout.pdf"
    _write_text_pdf(
        layout_path,
        (
            (
                "Quarterly Results Table",
                "Region | Units | Revenue",
                "North | 42 | 1200 credits",
                "South | 37 | 980 credits",
                "Column A: left-side finding",
                "Column B: right-side finding",
            ),
        ),
    )

    scanned_path = directory / "synthetic_scanned.pdf"
    _write_scanned_pdf(scanned_path)

    return (
        ParserFixture(
            fixture_id="docx_paragraph_and_table",
            path=docx_path,
            expected_page_count=1,
            expected_facts=(
                (1, "retention period is 30 days"),
                (1, "Access | Multi-factor authentication"),
            ),
        ),
        ParserFixture(
            fixture_id="digital_multipage",
            path=digital_path,
            expected_page_count=2,
            expected_facts=(
                (1, "Retention period: 45 days"),
                (2, "Payment due: 30 calendar days"),
            ),
        ),
        ParserFixture(
            fixture_id="table_and_columns",
            path=layout_path,
            expected_page_count=1,
            expected_facts=(
                (1, "Region | Units | Revenue"),
                (1, "North | 42 | 1200 credits"),
                (1, "Column A: left-side finding"),
                (1, "Column B: right-side finding"),
            ),
        ),
        ParserFixture(
            fixture_id="scanned_invoice",
            path=scanned_path,
            expected_page_count=1,
            expected_facts=((1, "Invoice total"), (1, "123.45 dollars")),
            require_bounding_box=True,
        ),
    )


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def evaluate_fixtures(fixtures: tuple[ParserFixture, ...]) -> dict[str, Any]:
    fact_total = 0
    facts_found = 0
    expected_pages = 0
    pages_with_text = 0
    pages_with_layout = 0
    pages_requiring_layout = 0
    parser_tiers: Counter[str] = Counter()
    fixture_results: list[dict[str, Any]] = []

    for fixture in fixtures:
        if fixture.path.suffix.lower() == ".docx":
            parsed_pages = parse_docx(fixture.path)
        else:
            parsed_pages = parse_pdf(fixture.path, max_cpu_workers=2)
        by_number = {page.page_number: page for page in parsed_pages}
        page_text = {number: _normalize(page.text) for number, page in by_number.items()}
        fixture_fact_total = 0
        fixture_facts_found = 0
        for expected_page, expected_text in fixture.expected_facts:
            fixture_fact_total += 1
            fact_total += 1
            if _normalize(expected_text) in page_text.get(expected_page, ""):
                fixture_facts_found += 1
                facts_found += 1

        page_total = fixture.expected_page_count
        expected_pages += page_total
        fixture_pages_with_text = sum(
            bool(page_text.get(page_number)) for page_number in range(1, page_total + 1)
        )
        pages_with_text += fixture_pages_with_text

        fixture_layout_pages = 0
        for page_number in range(1, page_total + 1):
            page = by_number.get(page_number)
            if page is None:
                continue
            parser_tiers.update([page.parser_tier])
            if any(block.bbox is not None for block in page.blocks):
                fixture_layout_pages += 1
        if fixture.require_bounding_box:
            pages_requiring_layout += page_total
            pages_with_layout += fixture_layout_pages

        fixture_results.append(
            {
                "fixture_id": fixture.fixture_id,
                "expected_pages": page_total,
                "parsed_pages": len(parsed_pages),
                "pages_with_text": fixture_pages_with_text,
                "facts_found": fixture_facts_found,
                "facts_total": fixture_fact_total,
                "layout_pages_with_bbox": fixture_layout_pages,
                "parser_tiers": dict(Counter(page.parser_tier for page in parsed_pages)),
            }
        )

    fact_recall = facts_found / fact_total if fact_total else 1.0
    page_coverage = pages_with_text / expected_pages if expected_pages else 1.0
    layout_metadata_rate = (
        pages_with_layout / pages_requiring_layout if pages_requiring_layout else 1.0
    )
    metrics: dict[str, Any] = {
        "facts_found": facts_found,
        "facts_total": fact_total,
        "fact_recall": fact_recall,
        "pages_with_text": pages_with_text,
        "expected_pages": expected_pages,
        "page_coverage": page_coverage,
        "layout_pages_with_bbox": pages_with_layout,
        "pages_requiring_layout": pages_requiring_layout,
        "layout_metadata_rate": layout_metadata_rate,
        "parser_tiers": dict(parser_tiers),
        "fixtures": fixture_results,
    }
    metrics["passed"] = (
        fact_recall >= MIN_FACT_RECALL
        and page_coverage >= MIN_PAGE_COVERAGE
        and layout_metadata_rate >= MIN_LAYOUT_METADATA_RATE
    )
    return metrics


def run_parser_evaluation(output_dir: Path | None = None) -> dict[str, Any]:
    if output_dir is None:
        with tempfile.TemporaryDirectory(prefix="documind-parser-eval-") as temp_dir:
            fixtures = create_fixtures(Path(temp_dir))
            return evaluate_fixtures(fixtures)
    return evaluate_fixtures(create_fixtures(output_dir))


def main() -> int:
    metrics = run_parser_evaluation()
    print(json.dumps(metrics, indent=2))
    print("PARSER EVAL GATE PASSED" if metrics["passed"] else "PARSER EVAL GATE FAILED")
    return 0 if metrics["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
