"""
Profiles an ingested document and picks the chunking strategy to use.

Rules are intentionally simple and cheap (regex + char counts, no LLM calls)
so this runs instantly during ingestion. Thresholds were chosen from
published chunking-evaluation research (Chroma's "Evaluating Chunking
Strategies for Retrieval" report, NVIDIA's chunking benchmark, and the
"Adaptive Chunking" paper) rather than guessed:

  - Table-heavy content (markdown tables from pymupdf4llm / mammoth)
    -> table_aware: never split a table row mid-cell.
  - Structured docs (manuals, reports, catalogs with detectable headings)
    -> hierarchical: preserves the document's own organization.
  - Long docs with no clear heading structure (long narrative/prose)
    -> semantic: topic-aware splitting pays off once a doc is long enough
       to drift across several topics.
  - Everything else (short/medium, general-purpose docs)
    -> recursive: cheapest strong baseline, per Chroma's findings.

fixed_size is never auto-picked -- it's kept only as the naive baseline for
compare_chunking.py, since research consistently shows it's the weakest
option once word/sentence boundaries matter.
"""

from src.chunking.strategies import heading_lines_in_document, _TABLE_LINE_RE

HEADING_RATIO_THRESHOLD = 0.02  # >=2% of non-empty lines look like headings
HEADING_RATIO_SANITY_CAP = 0.35  # loose backstop only -- isolation-aware detection in
# heading_lines_in_document() is the primary defense
# against false positives; this just catches truly
# pathological cases without penalizing short, genuinely
# heading-dense documents (small docs naturally have
# higher heading-to-body ratios than long reports).
LONG_DOC_CHAR_THRESHOLD = 30_000  # ~30k chars, roughly a 10+ page document
TABLE_LINE_RATIO_THRESHOLD = 0.15  # >=15% of non-empty lines are markdown table rows


def _table_line_ratio(documents) -> float:
    total, table_lines = 0, 0
    for doc in documents:
        for line in doc.page_content.split("\n"):
            if not line.strip():
                continue
            total += 1
            if _TABLE_LINE_RE.match(line):
                table_lines += 1
    return table_lines / total if total else 0.0


def _heading_ratio(documents) -> float:
    total, headings = 0, 0
    for doc in documents:
        lines = doc.page_content.split(
            "\n"
        )  # keep blank lines: they break up wrap-runs correctly
        heading_idxs = heading_lines_in_document(lines)
        total += sum(1 for l in lines if l.strip())
        headings += sum(1 for i in heading_idxs if lines[i].strip())
    return headings / total if total else 0.0


def profile_document(documents) -> dict:
    total_chars = sum(len(d.page_content) for d in documents)
    table_ratio = _table_line_ratio(documents)

    if table_ratio >= TABLE_LINE_RATIO_THRESHOLD:
        return {
            "strategy": "table_aware",
            "reason": (
                f"{table_ratio:.1%} of lines are markdown table rows -- keeping "
                f"table blocks intact instead of splitting through them."
            ),
            "heading_ratio": 0.0,
            "table_ratio": round(table_ratio, 4),
            "total_chars": total_chars,
        }

    heading_ratio = _heading_ratio(documents)

    if HEADING_RATIO_THRESHOLD <= heading_ratio <= HEADING_RATIO_SANITY_CAP:
        strategy = "hierarchical"
        reason = (
            f"{heading_ratio:.1%} of lines look like headings -- "
            f"treating this as a structured document (manual/report/catalog)."
        )
    elif total_chars >= LONG_DOC_CHAR_THRESHOLD:
        strategy = "semantic"
        if heading_ratio > HEADING_RATIO_SANITY_CAP:
            reason = (
                f"{heading_ratio:.1%} of lines matched heading patterns, which is implausibly "
                f"high for real structure (likely PDF line-wrap noise) -- falling back to "
                f"topic-aware splitting on this long document ({total_chars:,} chars)."
            )
        else:
            reason = (
                f"Long document ({total_chars:,} chars) with no clear heading "
                f"structure -- topic-aware splitting should help retrieval."
            )
    else:
        strategy = "recursive"
        reason = (
            f"General-purpose document ({total_chars:,} chars) -- "
            f"recursive splitting is the strongest cheap default."
        )

    return {
        "strategy": strategy,
        "reason": reason,
        "heading_ratio": round(heading_ratio, 4),
        "total_chars": total_chars,
    }
