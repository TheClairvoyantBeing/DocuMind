"""LanceDB storage and hybrid retrieval for provenance-preserving chunks."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from documind.indexing.chunker import TextChunk
from documind.indexing.embeddings import EMBEDDING_DIMENSION


class LanceChunkStore:
    """Persist text, dense vectors, and exact chunk provenance in LanceDB."""

    def __init__(
        self,
        uri: Path,
        *,
        table_name: str = "chunks",
        vector_dimension: int = EMBEDDING_DIMENSION,
    ) -> None:
        if vector_dimension < 1:
            raise ValueError("vector_dimension must be positive")
        import lancedb
        import pyarrow as pa

        self.vector_dimension = vector_dimension
        self.table_name = table_name
        self.uri = Path(uri)
        self.uri.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.uri))
        self.schema = pa.schema(
            [
                pa.field("chunk_id", pa.string()),
                pa.field("doc_id", pa.string()),
                pa.field("batch_id", pa.string()),
                pa.field("page_number", pa.int32()),
                pa.field("block_index", pa.int32()),
                pa.field("chunk_index", pa.int32()),
                pa.field("text", pa.string()),
                pa.field("block_type", pa.string()),
                pa.field("parser_tier", pa.string()),
                pa.field("bbox_json", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), vector_dimension)),
            ]
        )
        if self.db.table_exists([table_name]):
            self.table = self.db.open_table(table_name)
            actual_dimension = self.table.schema.field("vector").type.list_size
            if actual_dimension != vector_dimension:
                raise ValueError(
                    f"Existing index dimension {actual_dimension} does not match "
                    f"requested dimension {vector_dimension}"
                )
        else:
            self.table = self.db.create_table(table_name, schema=self.schema)

    def upsert(self, chunks: list[TextChunk], vectors: np.ndarray) -> int:
        """Upsert chunks by stable ID; return the number of indexed chunks."""
        import pyarrow as pa

        if vectors.ndim != 2 or vectors.shape != (
            len(chunks),
            self.vector_dimension,
        ):
            raise ValueError(
                f"Expected vectors with shape ({len(chunks)}, {self.vector_dimension})"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("vectors must contain only finite values")
        rows = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            bbox = (
                json.dumps(asdict(chunk.bbox), separators=(",", ":"))
                if chunk.bbox is not None
                else None
            )
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "batch_id": chunk.batch_id,
                    "page_number": chunk.page_number,
                    "block_index": chunk.block_index,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "block_type": chunk.block_type,
                    "parser_tier": chunk.parser_tier,
                    "bbox_json": bbox,
                    "vector": vector.astype(np.float32, copy=False).tolist(),
                }
            )
        if not rows:
            return 0

        incoming = pa.Table.from_pylist(rows, schema=self.schema)
        (
            self.table.merge_insert("chunk_id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(incoming)
        )
        return len(rows)

    def delete_batch(self, batch_id: str) -> None:
        if not batch_id.strip():
            raise ValueError("batch_id must not be empty")
        escaped_batch_id = batch_id.replace("'", "''")
        self.table.delete(f"batch_id = '{escaped_batch_id}'")

    def delete_document(self, batch_id: str, doc_id: str) -> None:
        if not batch_id.strip() or not doc_id.strip():
            raise ValueError("batch_id and doc_id must not be empty")
        escaped_batch_id = batch_id.replace("'", "''")
        escaped_doc_id = doc_id.replace("'", "''")
        self.table.delete(
            f"batch_id = '{escaped_batch_id}' AND doc_id = '{escaped_doc_id}'"
        )

    def ensure_text_index(self) -> None:
        """Create or refresh the BM25 full-text index over chunk text."""
        from lancedb.index import FTS

        self.table.create_index("text", config=FTS(), replace=True)

    def has_index_for_column(self, column: str) -> bool:
        return any(
            column in index.columns
            for index in self.table.list_indices()
        )

    def ensure_vector_index(self) -> None:
        """Create a cosine IVF-Flat index when the corpus is large enough to train."""
        row_count = self.table.count_rows()
        if row_count < 256:
            return
        partitions = max(1, min(16, row_count // 128))
        from lancedb.index import IvfFlat

        self.table.create_index(
            "vector",
            config=IvfFlat(distance_type="cosine", num_partitions=partitions),
            replace=True,
        )

    def search(
        self,
        query: str,
        query_vector: np.ndarray,
        *,
        limit: int = 8,
        batch_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return hybrid-ranked rows, optionally restricted to one ingestion batch."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if limit < 1:
            raise ValueError("limit must be positive")
        vector = np.asarray(query_vector, dtype=np.float32)
        if vector.shape != (self.vector_dimension,) or not np.isfinite(vector).all():
            raise ValueError(
                f"query_vector must be a finite vector of dimension {self.vector_dimension}"
            )

        search = (
            self.table.search(
                query_type="hybrid",
                vector_column_name="vector",
                fts_columns="text",
            )
            .vector(vector)
            .text(query)
        )
        if batch_id is not None:
            if not batch_id.strip():
                raise ValueError("batch_id must not be empty")
            escaped_batch_id = batch_id.replace("'", "''")
            search = search.where(
                f"batch_id = '{escaped_batch_id}'",
                prefilter=True,
            )
        rows: list[dict[str, Any]] = list(search.limit(limit).to_list())
        for row in rows:
            bbox_json = row.pop("bbox_json", None)
            row["bbox"] = json.loads(bbox_json) if bbox_json else None
            row.pop("vector", None)
            for key, value in tuple(row.items()):
                if isinstance(value, float) and not math.isfinite(value):
                    row[key] = None
        return rows
