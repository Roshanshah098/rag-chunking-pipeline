"""
Profiles a DOCX (cheap, no LLM calls) and picks which loader to use for it.

Docx2txtLoader (the project's original default) only pulls plain text --
it silently drops tables and images entirely. That's fine for prose-only
docs, but for docs with real tables (spec sheets, certificates, price
lists -- same category as the table-heavy PDFs handled by pymupdf4llm in
loader_profiler.py) it throws away exactly the structure you need.

Two loaders:
  - docx2txt : plain text only, cheapest, fine for prose-only docs.
  - mammoth  : converts to HTML/markdown, preserving tables as proper
               markdown tables (rows/cells intact) instead of losing them.
               Chosen whenever the document actually has table content.

Images are inspected but not currently a routing signal on their own:
docx images are rarely meaningful for a text RAG pipeline (logos, letterhead,
decorative content) unless the surrounding text depends on them. `has_images`
is still reported in the profile so it's visible in ingestion metadata / logs
if you want to add image extraction or captioning later.
"""

import zipfile

from docx import Document as DocxDocument

TABLE_ROW_THRESHOLD = (
    3  # >= this many total table rows across the doc counts as "has real tables"
)


def profile_docx(path: str) -> dict:
    doc = DocxDocument(path)

    total_rows = sum(len(t.rows) for t in doc.tables)
    has_tables = total_rows >= TABLE_ROW_THRESHOLD

    # cheap image check: DOCX embeds images as media parts inside the zip container
    try:
        with zipfile.ZipFile(path) as z:
            has_images = any(name.startswith("word/media/") for name in z.namelist())
    except zipfile.BadZipFile:
        has_images = False

    if has_tables:
        loader = "mammoth"
        reason = (
            f"{len(doc.tables)} table(s), {total_rows} total rows -- using mammoth "
            f"to preserve table structure as markdown instead of losing it."
        )
    else:
        loader = "docx2txt"
        reason = "No significant table content -- using the default Docx2txtLoader."

    return {
        "loader": loader,
        "reason": reason,
        "n_tables": len(doc.tables),
        "table_rows": total_rows,
        "has_images": has_images,
    }
