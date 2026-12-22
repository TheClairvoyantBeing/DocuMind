# Changelog

All notable changes to DocuMind are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-22

### Added
- Bounded FIFO/terminal-first job eviction cap (`max_jobs = 256`) on `BatchJobManager` in `documind/api/jobs.py` with unit tests.
- `BatchJobDependencies` dataclass wrapping background job execution dependencies.
- Extracted FastAPI route handlers from `documind/api/app.py` into `documind/api/routes.py` while keeping all routes and monkeypatch hooks backwards compatible.
- End-to-end multi-page PDF and DOCX evaluation test (`tests/test_real_document_eval.py`) generating real PDF/DOCX bytes (`pypdf` / `python-docx`) with zero network dependency.
- Strict `mypy` overrides for `documind.api.*` and `documind.rag.*` and CI expansion to `mypy documind benchmarks`.
- Negative bounds tests for `chunk_size <= 0`, `overlap < 0`, `overlap >= chunk_size`, and boolean inputs in `tests/test_chunker.py`.

### Changed
- Added explicit precondition guards and a hard iteration ceiling to `_split_text` in `documind/indexing/chunker.py`.
- Decomposed `ingest_directory` (`documind/ingestion/batch.py`), `index_batch` (`documind/indexing/pipeline.py`), and `run_answer_evaluation` (`evals/answer_eval.py`) into focused helpers `<= 60` lines with nesting depth `<= 3`.
- Replaced dynamic `getattr` access in `documind/rag/answerer.py` with `@runtime_checkable` `Protocol` checks.
- Removed `sys.path` mutation hacks from `evals/answer_eval.py`, `evals/retrieval_eval.py`, and `evals/run_eval.py`.

### Fixed
- Resolved all `mypy 2.5.0` errors in `documind/api/jobs.py` and `documind/indexing/store.py`.

## [0.1.0] - 2026-12-20

### Added
- Initial local-first document intelligence engine using `pypdf`, `Docling`, `python-docx`, `LanceDB`, and `SQLite`.
- Loopback-only FastAPI web interface and Typer CLI (`documind`) with grounded verbatim citation verification.
- Evaluation harness (`evals/`) and unit/integration test suite (`tests/`).
- GitHub Actions CI workflow (`.github/workflows/ci.yml`), `.pre-commit-config.yaml`, and `SECURITY.md`.
- Extracted inline web UI HTML/CSS/JS to `documind/api/static/index.html` and added bounded `pollProgress` retries.
