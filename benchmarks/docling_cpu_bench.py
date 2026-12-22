"""Docling CPU table-extraction benchmark (ported from seshat, parameterized)."""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Docling CPU PDF parsing.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("data/sample.pdf"),
        help="Path to a born-digital PDF file to benchmark (default: data/sample.pdf).",
    )
    parser.add_argument("--threads", type=int, default=8, help="CPU thread count.")
    parser.add_argument("--max-pages", type=int, default=20, help="Pages to parse.")
    args = parser.parse_args()

    if not args.pdf.exists():
        raise FileNotFoundError(
            f"PDF not found at {args.pdf}. Pass a local PDF with --pdf <path>."
        )

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.table_structure_options = TableStructureOptions(
        mode=TableFormerMode.FAST
    )
    pipeline_options.accelerator_options = AcceleratorOptions(
        num_threads=args.threads,
        device=AcceleratorDevice.CPU,
    )

    init_start = time.perf_counter()
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    print(f"[Init] Converter ready in {time.perf_counter() - init_start:.2f}s.")

    run_start = time.perf_counter()
    result = converter.convert(str(args.pdf), page_range=(1, args.max_pages))
    elapsed = time.perf_counter() - run_start
    md_len = len(result.document.export_to_markdown())
    print(
        f"[Done] Parsed up to {args.max_pages} pages of {args.pdf.name} "
        f"in {elapsed:.2f}s ({md_len:,} markdown chars)."
    )


if __name__ == "__main__":
    main()