# Changelog

All notable changes to DocuMind are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) pinning `uv 0.14.0`, `ruff 0.17.7`, `mypy 2.5.0`, and `pytest 9.2.0` with least-privilege `permissions: contents: read`.
- `.pre-commit-config.yaml` configured for `pre-commit 4.7.0` and `ruff 0.17.7`.
- `SECURITY.md` documenting the loopback-only threat model and upload hardening.

### Changed
- Extracted inline web UI HTML/CSS/JS from `documind/api/app.py` to `documind/api/static/index.html`.
- Split background job tracking and progress aggregation from `documind/api/app.py` into `documind/api/jobs.py` (`app.py` <= 250 lines).
- Introduced `ParseFileOptions`, `DocumentRecord`, and `PageRecord` dataclasses in `documind/ingestion/`.
- Added bounded retry logic (`maxRetries = 10` with exponential backoff capped at 15s) to `pollProgress`.
- Darkened `--muted` from `#73757d` to `#595b62` for improved WCAG AA contrast.
- Added `aria-label` to the document processing progress bar.

### Removed
- Removed internal agent scaffolding under `.github/agents/`, `.github/hooks/`, and `.github/skills/`.

## [0.1.0] - 2026-12-20

### Added
- Initial local-first document intelligence engine using `pypdf`, `Docling`, `python-docx`, `LanceDB`, and `SQLite`.
- Loopback-only FastAPI web interface and Typer CLI (`documind`) with grounded verbatim citation verification.
- Evaluation harness (`evals/`) and unit/integration test suite (`tests/`).
