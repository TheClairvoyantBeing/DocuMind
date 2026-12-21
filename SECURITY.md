# Security Policy

## Scope & Threat Model

DocuMind is a **local-first, single-user** document intelligence application designed to bind strictly to loopback (`127.0.0.1`). It is **not** designed or hardened to be exposed directly to the public internet or shared multi-tenant networks.

### Built-in Controls
- **Loopback origin guard:** Mutating HTTP requests (`POST`, `PUT`, `PATCH`, `DELETE`) carrying an `Origin` header that does not match the server origin are rejected with HTTP `403`.
- **Upload validation:** Only `.pdf` and `.docx` extensions are accepted (HTTP `415` otherwise). Uploaded files are written to UUID-scoped batch directories using sequential safe filenames (`upload_01.ext`), eliminating path-traversal filenames.
- **Bounded streaming:** Multipart uploads stream in 1 MiB chunks with hard limits of `10` files per batch, `100 MiB` per file, and `500 MiB` per batch (HTTP `413` on breach).
- **Local storage:** SQLite checkpoints, LanceDB indexes, and uploaded copies stay under `.documind_data/` (gitignored).
- **No external docs exposure:** FastAPI Swagger/ReDoc routes are disabled by default (`docs_url=None, redoc_url=None`).

### Known Limitations
- No user authentication or TLS termination is bundled; run DocuMind only on a trusted loopback interface.
- Optional cloud LLM routing via LiteLLM sends retrieved chunk excerpts to whichever external provider you configure in your environment. Use local Ollama models if documents must never leave the machine.
- Local ingestion writes session logs only to ignored `*.log` paths.

## Reporting a Vulnerability

Please report suspected security issues privately via GitHub Security Advisories for this repository rather than opening a public issue. Include reproduction steps, affected file paths, and impact.
