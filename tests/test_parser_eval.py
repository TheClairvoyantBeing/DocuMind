from __future__ import annotations

from pathlib import Path

import pytest

from documind.ingestion.parser import BoundingBox, ParsedBlock, ParsedPage
from evals import parser_eval
from evals.parser_eval import ParserFixture, evaluate_fixtures


def test_parser_eval_reports_fact_coverage_and_layout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fixture = ParserFixture(
        fixture_id="synthetic",
        path=tmp_path / "synthetic.pdf",
        expected_page_count=1,
        expected_facts=((1, "Expected fact"),),
        require_bounding_box=True,
    )
    page = ParsedPage(
        page_number=1,
        parser_tier="tier1_docling",
        confidence=None,
        blocks=(
            ParsedBlock(
                text="An EXPECTED   FACT is present.",
                label="paragraph",
                bbox=BoundingBox(1, 2, 3, 4),
            ),
        ),
    )
    monkeypatch.setattr(parser_eval, "parse_pdf", lambda *_args, **_kwargs: (page,))

    metrics = evaluate_fixtures((fixture,))

    assert metrics["passed"] is True
    assert metrics["fact_recall"] == 1.0
    assert metrics["page_coverage"] == 1.0
    assert metrics["layout_metadata_rate"] == 1.0
    assert metrics["parser_tiers"] == {"tier1_docling": 1}


def test_parser_eval_gate_fails_missing_expected_fact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fixture = ParserFixture(
        fixture_id="missing",
        path=tmp_path / "missing.pdf",
        expected_page_count=1,
        expected_facts=((1, "Expected fact"),),
    )
    page = ParsedPage(
        page_number=1,
        parser_tier="tier0_native",
        confidence=1.0,
        blocks=(ParsedBlock(text="Different content", label="text", bbox=None),),
    )
    monkeypatch.setattr(parser_eval, "parse_pdf", lambda *_args, **_kwargs: (page,))

    metrics = evaluate_fixtures((fixture,))

    assert metrics["fact_recall"] == 0.0
    assert metrics["passed"] is False


def test_parser_eval_gate_fails_missing_page_and_bbox(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fixture = ParserFixture(
        fixture_id="missing-layout",
        path=tmp_path / "missing-layout.pdf",
        expected_page_count=1,
        expected_facts=((1, "Expected fact"),),
        require_bounding_box=True,
    )
    monkeypatch.setattr(parser_eval, "parse_pdf", lambda *_args, **_kwargs: ())

    metrics = evaluate_fixtures((fixture,))

    assert metrics["page_coverage"] == 0.0
    assert metrics["layout_metadata_rate"] == 0.0
    assert metrics["passed"] is False
