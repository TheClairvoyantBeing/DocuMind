---
name: documind-implementation
description: Use when planning or implementing DocuMind features, installing project tools, or validating a vertical slice against its Windows hardware and evaluation gates.
---

# DocuMind phased implementation

1. Read `AGENTS.md`, `IMPLEMENTATION_PLAN.md`, and the relevant code/tests.
2. Identify the current phase and its explicit exit gate. Work on one slice only.
3. Keep setup staged: Python 3.11 and test/lint tooling first; parser dependencies
   later; model weights and GPU extras only after their CPU prerequisites pass.
4. Preserve Windows-safe paths/concurrency, stream documents, checkpoint per page,
   and isolate failures per file.
5. Add focused regression tests and run the exact gate. Parser, chunker, retrieval,
   or prompt changes also require the Golden Eval.
6. Stop on a failed gate. Report the failed command and concrete blocker instead of
   starting the next phase or hiding the failure.

Do not introduce a second vector store, an OCR registry, large default models,
unbounded worker pools, or unrelated features.
