"""
Chunking strategy implementations.

Each function takes langchain Document objects and returns a list of chunked
Documents. Every chunk gets metadata["strategy"] set so it's traceable which
method produced it — useful both for the ingest pipeline and for the
comparison tool (compare_chunking.py).

Strategies implemented (see project README / chat discussion for why the
other two from the infographic — Modality-Specific and Agentic — are not
included yet):

  1. fixed_size    - naive char-count slicing, ignores word/sentence boundaries
  2. recursive      - langchain's RecursiveCharacterTextSplitter (the old default)
  3. semantic       - splits at embedding-similarity drops between sentences
  4. hierarchical   - splits on detected heading lines, preserves heading in metadata
  5. table_aware    - keeps markdown table blocks whole instead of splitting through them
"""

import re

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

_HEADING_NUMBERED_RE = re.compile(r"^\d+(\.\d+)*[\.\)]?\s+\S")
_HEADING_KEYWORD_RE = re.compile(
    r"^(chapter|section|part|appendix)\s+\w+", re.IGNORECASE
)
_ENDS_WITH_PUNCT_RE = re.compile(r"[\.!?,;:]$")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")


def _split_sentences(text: str):
    text = text.strip()
    if not text:
        return []
    sentences = _SENTENCE_SPLIT_RE.split(text)
    return [s.strip() for s in sentences if s.strip()]


def is_heading_line(line: str) -> bool:
    """
    Heuristic heading detector for plain-text extracted from PDFs/DOCX,
    where real font/size metadata is usually lost. Only numbered headings
    ("1. Introduction"), keyword headings ("Chapter 3"), and ALL-CAPS labels
    are treated as strong signals on their own. A generic short Title-Case
    line is deliberately NOT enough by itself -- PDF text extraction often
    wraps body text into short capitalized-looking fragments (column layouts,
    contact blocks, tables), and that alone produced ~40% false-positive
    "headings" on a real test document. Use heading_lines_in_document below
    for that weaker signal, gated on surrounding context.
    """
    line = line.strip()
    if not line or len(line) > 80:
        return False
    if _HEADING_KEYWORD_RE.match(line):
        return True
    if _HEADING_NUMBERED_RE.match(line):
        return True
    if line.isupper() and 1 <= len(line.split()) <= 10:
        return True
    return False


def _is_title_case_candidate(line: str) -> bool:
    """Weaker signal used only in combination with isolation-in-context (see below)."""
    line = line.strip()
    if not line or len(line) > 80:
        return False
    if _ENDS_WITH_PUNCT_RE.search(line):
        return False
    words = line.split()
    if not (1 <= len(words) <= 12):
        return False
    cap_ratio = sum(1 for w in words if w[:1].isupper()) / len(words)
    return cap_ratio >= 0.7


def heading_lines_in_document(lines) -> list:
    """
    Two-pass detection over a document's lines (in order):
      1. Strong signals (is_heading_line) always count.
      2. Title-Case candidates only count if they're ISOLATED -- i.e. not
         part of a run of 2+ consecutive short lines, which is the signature
         of wrapped body text rather than a real heading.
    Returns the list of line indices treated as headings.
    """
    candidates = [_is_title_case_candidate(l) for l in lines]
    strong = [is_heading_line(l) for l in lines]

    heading_idxs = []
    for i, line in enumerate(lines):
        if strong[i]:
            heading_idxs.append(i)
            continue
        if candidates[i]:
            prev_is_candidate = i > 0 and candidates[i - 1]
            next_is_candidate = i < len(lines) - 1 and candidates[i + 1]
            if not prev_is_candidate and not next_is_candidate:
                heading_idxs.append(i)
    return heading_idxs


def _cosine_sim(a, b) -> float:
    a, b = np.array(a), np.array(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)


# ---------------------------------------------------------------------------
# 1. Fixed-size: raw character slicing, no awareness of words/sentences.
#    This is deliberately "dumb" -- it's the baseline everything else is
#    measured against, matching the infographic's own description.
# ---------------------------------------------------------------------------
def fixed_size_split(documents, chunk_size: int, chunk_overlap: int):
    chunks = []
    step = max(chunk_size - chunk_overlap, 1)
    for doc in documents:
        text = doc.page_content
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size]
            if piece.strip():
                chunks.append(
                    Document(
                        page_content=piece,
                        metadata={**doc.metadata, "strategy": "fixed_size"},
                    )
                )
            start += step
    return chunks


# ---------------------------------------------------------------------------
# 2. Recursive: langchain's standard splitter. Tries paragraph breaks first,
#    falls back to line breaks, then spaces, then hard character cuts.
#    This was the project's original (and still default) strategy.
# ---------------------------------------------------------------------------
def recursive_split(documents, chunk_size: int, chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for c in chunks:
        c.metadata["strategy"] = "recursive"
    return chunks


# ---------------------------------------------------------------------------
# 3. Semantic: embeds each sentence, finds where consecutive-sentence
#    similarity drops sharply (a topic shift), and cuts there instead of
#    at a fixed length. Any resulting chunk that's still too big gets a
#    recursive re-split as a size guardrail.
# ---------------------------------------------------------------------------
def semantic_split(
    documents,
    embeddings,
    chunk_size: int,
    chunk_overlap: int,
    breakpoint_percentile: int = 90,
):
    guardrail = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    all_chunks = []

    for doc in documents:
        sentences = _split_sentences(doc.page_content)
        if len(sentences) < 2:
            if sentences:
                all_chunks.append(
                    Document(
                        page_content=" ".join(sentences),
                        metadata={**doc.metadata, "strategy": "semantic"},
                    )
                )
            continue

        vectors = embeddings.embed_documents(sentences)
        distances = [
            1 - _cosine_sim(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)
        ]
        threshold = float(np.percentile(distances, breakpoint_percentile))

        groups, current = [], [sentences[0]]
        for i, dist in enumerate(distances):
            if dist > threshold:
                groups.append(current)
                current = [sentences[i + 1]]
            else:
                current.append(sentences[i + 1])
        if current:
            groups.append(current)

        for group in groups:
            text = " ".join(group)
            piece_doc = Document(
                page_content=text, metadata={**doc.metadata, "strategy": "semantic"}
            )
            if len(text) > chunk_size * 1.5:
                all_chunks.extend(guardrail.split_documents([piece_doc]))
            else:
                all_chunks.append(piece_doc)

    return all_chunks


# ---------------------------------------------------------------------------
# 4. Hierarchical: groups content under detected heading lines (Title ->
#    Section), keeps the heading as chunk metadata, then recursively splits
#    any section still bigger than chunk_size.
# ---------------------------------------------------------------------------
def hierarchical_split(documents, chunk_size: int, chunk_overlap: int):
    sections = []
    current_heading = "Document Start"
    current_body = []

    for doc in documents:
        lines = doc.page_content.split("\n")
        heading_idxs = set(heading_lines_in_document(lines))
        for i, line in enumerate(lines):
            if i in heading_idxs:
                if current_body:
                    sections.append((current_heading, "\n".join(current_body)))
                current_heading = line.strip()
                current_body = []
            else:
                current_body.append(line)
    if current_body:
        sections.append((current_heading, "\n".join(current_body)))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = []
    for heading, body in sections:
        body = body.strip()
        if not body:
            continue
        sub_docs = splitter.create_documents(
            [body],
            metadatas=[{"heading": heading, "strategy": "hierarchical"}],
        )
        chunks.extend(sub_docs)
    return chunks


# ---------------------------------------------------------------------------
# 5. Table-aware: for markdown output (pymupdf4llm PDF tables, mammoth DOCX
#    tables). Keeps each markdown table block whole as a single chunk instead
#    of letting recursive/semantic splitting cut through it mid-row -- a
#    table row split across two chunks loses the column it belongs to.
#    Non-table prose segments around the tables still go through the normal
#    recursive splitter.
# ---------------------------------------------------------------------------
def _extract_table_blocks(text: str):
    """Returns ordered [(is_table: bool, segment_text: str), ...]. A run of
    markdown table-row lines (>=2 lines) counts as a table block; a single
    stray '|'-containing line doesn't."""
    lines = text.split("\n")
    raw_segments, buf, buf_is_table = [], [], None
    for line in lines:
        is_table_line = bool(_TABLE_LINE_RE.match(line))
        if buf_is_table is None or is_table_line == buf_is_table:
            buf.append(line)
            buf_is_table = is_table_line
        else:
            raw_segments.append((buf_is_table, "\n".join(buf)))
            buf, buf_is_table = [line], is_table_line
    if buf:
        raw_segments.append((buf_is_table, "\n".join(buf)))

    # demote single-line "table" segments (stray pipe, not a real table) to prose,
    # then merge adjacent same-type segments back together
    merged = []
    for is_table, seg in raw_segments:
        if is_table and seg.count("\n") < 1:
            is_table = False
        if merged and merged[-1][0] == is_table:
            merged[-1] = (is_table, merged[-1][1] + "\n" + seg)
        else:
            merged.append((is_table, seg))
    return merged


def table_aware_split(documents, chunk_size: int, chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = []
    for doc in documents:
        for is_table, segment in _extract_table_blocks(doc.page_content):
            segment = segment.strip("\n")
            if not segment.strip():
                continue
            if is_table:
                chunks.append(
                    Document(
                        page_content=segment,
                        metadata={
                            **doc.metadata,
                            "strategy": "table_aware",
                            "content_type": "table",
                        },
                    )
                )
            else:
                sub_docs = splitter.create_documents(
                    [segment],
                    metadatas=[
                        {
                            **doc.metadata,
                            "strategy": "table_aware",
                            "content_type": "prose",
                        }
                    ],
                )
                chunks.extend(sub_docs)
    return chunks
