-- DocuMind SQLite Checkpoint Schema
-- Guarantees idempotent batch ingestion, per-page resume, and cascade deletion.

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS batches (
    batch_id       TEXT PRIMARY KEY,
    source_dir     TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'completed_with_errors', 'failed')),
    total_files    INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id           TEXT PRIMARY KEY,
    batch_id         TEXT NOT NULL REFERENCES batches(batch_id) ON DELETE CASCADE,
    file_path        TEXT NOT NULL,
    sha256           TEXT NOT NULL,
    file_size_bytes  INTEGER NOT NULL DEFAULT 0,
    page_count       INTEGER,
    status           TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'indexed', 'failed')),
    error_message    TEXT,
    updated_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (batch_id, sha256)
);

CREATE TABLE IF NOT EXISTS pages (
    page_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id         TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    page_number    INTEGER NOT NULL CHECK (page_number >= 1),
    parser_tier    TEXT CHECK (parser_tier IN ('tier0_native', 'tier1_docling', 'tier2_vlm')),
    confidence     REAL CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
    status         TEXT NOT NULL CHECK (status IN ('pending', 'parsed', 'indexed', 'failed')),
    content_json   TEXT,
    error_message  TEXT,
    updated_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (doc_id, page_number)
);

CREATE INDEX IF NOT EXISTS idx_documents_batch_status ON documents(batch_id, status);
CREATE INDEX IF NOT EXISTS idx_pages_doc_status ON pages(doc_id, status);
