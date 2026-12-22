# DocuMind — Local Document Intelligence & Hybrid RAG

DocuMind is a Windows-native, local-first document intelligence tool. It ingests PDF
and DOCX files, indexes their text and layout in LanceDB, and answers questions with
verifiable citations.

The default design targets a Windows 11 laptop with a 10-core CPU, 16 GB RAM, and a
4 GB NVIDIA GPU. Parsing, embeddings, and reranking run on CPU; the local answer model
runs through Ollama. External model providers are optional.

## What it does

- Extracts native PDF text first and uses CPU Docling OCR/layout extraction for pages
  that need it.
- Extracts DOCX paragraphs and tables in document order. DOCX is checkpointed as
  logical page 1 because physical pagination varies by renderer and fonts.
- Saves resumable per-page checkpoints in SQLite and stores dense plus full-text
  search data in LanceDB.
- Generates grounded answers with structured citations and verifies quoted text
  against the source before returning an answer.
- Offers a command-line workflow and a loopback-only browser notebook for upload,
  chat, and source management.

## Install

Install [uv](https://docs.astral.sh/uv/) and Python 3.11 or later, then run in
PowerShell:

```powershell
uv sync --extra dev --extra local-rag
uv run pytest -q
```

Dependency installation does not download model weights. Embedding and reranking
models download on first use; the CPU parser may also download its model assets the
first time OCR is needed.

## CLI

Ingest a folder, inspect the batch, then index it:

```powershell
uv run documind ingest .\documents
uv run documind status batch_<id-from-ingest-output>
uv run documind index batch_<id-from-ingest-output>
```

Ask a question, export the answer and citations, or delete a complete batch:

```powershell
uv run documind query batch_<batch-id> "What are the payment terms?"
uv run documind export batch_<batch-id> "What are the payment terms?" .\answer.json --format json
uv run documind export batch_<batch-id> "What are the payment terms?" .\answer.csv --format csv
uv run documind delete batch_<batch-id>
```

The default SQLite database and LanceDB index are stored under
`.documind_data\`. Use the CLI help (`uv run documind --help`) for configurable
database, index, and model options. Ingestion skips completed files when resumed and
records a failing file without aborting the rest of the batch.

## Browser notebook

Start the local UI:

```powershell
uv run documind serve
```

Open `http://127.0.0.1:8000`, then drag in or select PDF/DOCX files and ask questions
about the notebook. The UI shows the extraction/OCR/indexing stage, parsed and
indexed page counts, and a rough ETA after page totals are known. ETA is an estimate,
not a guarantee; image-heavy pages can take much longer.

Removing a source deletes its LanceDB chunks and SQLite checkpoint data and clears
the current chat, but retains the uploaded file copy. Upload limits are 10 files,
100 MiB per file, and 500 MiB per batch. The server binds to loopback; do not expose
it to an untrusted network.

## Local answer model

Install [Ollama](https://ollama.com/) and pull the configured small local model:

```powershell
ollama pull qwen2.5:3b
```

The default local path caps context at 4,096 tokens. Synthetic evaluation success
does not guarantee accuracy on real documents; check the cited source for important
decisions.

## Evaluation

Run the unit tests and deterministic citation/refusal check:

```powershell
uv run pytest -q
uv run ruff check .
uv run mypy documind benchmarks
uv run python evals\run_eval.py --baseline
```

### Measured metrics (v0.2.0)

| Check | Command | Measured Result |
| :--- | :--- | :--- |
| Full test suite (incl. real PDF/DOCX e2e) | `uv run pytest -q` | **91 passed** (1 warning, zero network dependency) |
| Deterministic golden eval (29 cases: 24 answerable, 5 unanswerable) | `uv run python evals\run_eval.py --baseline` | `retrieval_recall=1.0`, `span_verification_rate=1.0`, `citation_precision=1.0`, `unanswerable_refusal_rate=1.0` |
| Static typing (`strict = true` on `documind.api.*`, `documind.rag.*`) | `uv run mypy documind benchmarks` | **0 errors** (24 source files) |
| Linting | `uv run ruff check .` | **All checks passed** |

End-to-end real document verification (`tests/test_real_document_eval.py`) generates a real
3-page PDF (`pypdf`) and DOCX with paragraph + table (`python-docx`), runs SQLite checkpoint
ingestion, LanceDB hybrid indexing, verified verbatim citation extraction, and unanswerable
refusal with zero external network calls.

Model-backed evaluations are available separately:

```powershell
uv run python evals\parser_eval.py
uv run python evals\retrieval_eval.py
uv run python evals\answer_eval.py
```

The retrieval and answer evaluations use synthetic fixtures. The answer evaluation
requires the configured Ollama model; the retrieval evaluation downloads the pinned
CPU embedding and reranking models on first use.

## Local data and privacy

Documents, uploaded files, model caches, and SQLite/LanceDB state are local by
default. The browser API binds to `127.0.0.1`; optional cloud-provider use is not
enabled by the default local answer path.

The repository ignores `ignore/`, `pdfs/`, document files, environment files,
database files, and logs so local material is not accidentally added to a commit.
Keep credentials out of source control and configure optional provider keys only in
your local environment.

## Hardware and model notes

DocuMind limits CPU-heavy Docling work to at most two workers (`max_cpu_workers` in `1..2`,
default `1` for memory-constrained 16 GB Windows laptops where spawn duplicates process memory;
use `2` only when ingesting multi-page scanned PDFs on systems with ample headroom), streams
documents through page checkpoints, and keeps embeddings and reranking on CPU. Background
in-memory job tracking is capped at `max_jobs = 256` (evicting completed/failed jobs first).
GPU OCR remains deferred until evaluation shows a material need. See `pyproject.toml` for
dependencies and optional extras.

## Tech Stack

| Layer | Component |
| :--- | :--- |
| Parsing & OCR | Native PDF extraction + CPU Docling layout/OCR + DOCX parsing |
| Storage & Search | SQLite checkpoints + LanceDB dense & full-text hybrid index |
| Local Answer Model | Ollama (`qwen2.5:3b` default; external providers optional) |
| Tooling & Eval | Python 3.11+, `uv`, `pytest`, `ruff`, `mypy`, citation/refusal eval suite |

## Additional Benchmarks

`benchmarks/docling_cpu_bench.py` (ported from `seshat` as a parameterized CLI script) measures CPU-only Docling parsing throughput on any born-digital PDF: `python benchmarks/docling_cpu_bench.py --pdf path/to/file.pdf --max-pages 20`.
