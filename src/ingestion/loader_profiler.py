"""
Profiles a PDF (cheap, no LLM calls) and picks which loader to use for it.

Three loaders are supported, matching different document shapes:

  - pymupdf4llm  : converts to markdown, reconstructing tables properly.
                   Best for table-heavy docs (test reports, spec sheets,
                   compliance certificates) and for sparse/scanned PDFs
                   where plain text extraction pulls out very little.
  - pymupdf      : fast, layout-aware text extraction (fitz / PyMuPDFLoader).
                   Not auto-picked -- available as a manual override for
                   multi-column / dense layouts if pypdf's wrapping causes
                   problems (see chunking/strategies.py heading-detection
                   comments for why that wrapping matters downstream).
  - pypdf        : the project's original default (PyPDFLoader). Cheapest,
                   works well on plain single-column prose PDFs, and is what
                   the chunking profiler's thresholds were tuned against.

Detection is based on two cheap signals sampled from up to the first
SAMPLE_PAGES pages, using PyMuPDF directly (pymupdf4llm depends on it
anyway, so this adds no new runtime dependency):

  - table_page_ratio   : fraction of sampled pages containing a detected
                          table (fitz's built-in table finder).
  - avg_chars_per_page  : average extractable text length per sampled page.
                          Very low values usually mean a scanned page with
                          little or no real text layer.
"""

import fitz  # PyMuPDF

SAMPLE_PAGES = 5
TABLE_RATIO_THRESHOLD = 0.25  # >=25% of sampled pages have a detected table
LOW_TEXT_CHARS_PER_PAGE = 100  # below this, treat the page as text-sparse


def _sample_pdf(path: str) -> dict:
    doc = fitz.open(path)
    try:
        n_pages = doc.page_count
        sample_n = min(SAMPLE_PAGES, n_pages) or 1

        total_chars = 0
        pages_with_tables = 0

        for i in range(sample_n):
            page = doc[i]
            total_chars += len(page.get_text())

            try:
                tables = page.find_tables()
                if tables and len(tables.tables) > 0:
                    pages_with_tables += 1
            except Exception:
                # older PyMuPDF builds without table support -- skip this signal
                pass

        return {
            "n_pages": n_pages,
            "avg_chars_per_page": total_chars / sample_n,
            "table_page_ratio": pages_with_tables / sample_n,
        }
    finally:
        doc.close()


def profile_pdf(path: str) -> dict:
    stats = _sample_pdf(path)
    table_ratio = stats["table_page_ratio"]
    avg_chars = stats["avg_chars_per_page"]

    if table_ratio >= TABLE_RATIO_THRESHOLD:
        loader = "pymupdf4llm"
        reason = (
            f"{table_ratio:.0%} of sampled pages contain a detected table -- "
            f"using pymupdf4llm to preserve table structure as markdown."
        )
    elif avg_chars < LOW_TEXT_CHARS_PER_PAGE:
        loader = "pymupdf4llm"
        reason = (
            f"Only ~{avg_chars:.0f} chars/page of extractable text -- likely "
            f"scanned or image-heavy. pymupdf4llm tends to extract more than "
            f"plain-text loaders here, though a page with truly no text layer "
            f"(no OCR done yet) will still need OCR upstream -- this only helps "
            f"if the PDF already has a text layer, e.g. from a prior OCR pass."
        )
    else:
        loader = "pypdf"
        reason = (
            f"Standard text density (~{avg_chars:.0f} chars/page), no significant "
            f"table structure -- using the default PyPDFLoader."
        )

    return {"loader": loader, "reason": reason, **stats}
