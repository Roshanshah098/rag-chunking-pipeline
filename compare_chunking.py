"""
Standalone chunking comparison tool. Not part of the API -- run it manually
to see how each strategy performs on a real document before trusting the
auto-picker in production.

Usage:
    python compare_chunking.py path/to/document.pdf

What it measures (and why):
  - chunk_count / avg_len / std_len : cheap structural stats.
  - semantic_coherence              : average cosine similarity between
    consecutive sentences *within* each chunk. Higher means a chunk stays
    on one topic instead of gluing unrelated sentences together -- this is
    a direct proxy for retrieval precision (a coherent chunk is more likely
    to be exactly what a query needs, not a mix of relevant + irrelevant).
  - boundary_quality                : fraction of chunks that end at a
    natural sentence boundary rather than being cut off mid-word.

Ranking = weighted combination of the above, all normalized 0-1:
    0.45 * semantic_coherence + 0.35 * boundary_quality + 0.20 * efficiency (fewer chunks)
These weights are declared here, not hidden -- adjust WEIGHTS below if your
priorities differ.

NOTE on a metric that was removed: an earlier version of this script scored
"chunk-size consistency" (low std deviation of chunk lengths) as a positive.
That was a mistake -- it mechanically favors fixed_size, since fixed_size
*by construction* produces near-identical lengths every time, while
semantic/hierarchical are *supposed* to have variable lengths because they
follow natural content boundaries instead of a fixed character count.
Rewarding uniform size was rewarding fixed_size for doing the one thing it
can't help but do, not for chunking well. boundary_quality replaces it with
something that actually correlates with retrieval quality.

NOTE on degenerate cases (e.g. OCR'd scans): both semantic_coherence and
boundary_quality depend on detecting sentence boundaries. If the extracted
text has little normal punctuation (common with OCR'd tables/forms), both
metrics can come out 0.0 for every strategy -- at which point the ranking
silently collapses to "fewest chunks wins," which is not a real quality
signal. main() checks for and warns about this case explicitly.
"""

import json
import re
import statistics
import sys

import numpy as np

from src.chunking.chunker import clean_documents, get_chunk_params
from src.chunking.profiler import profile_document
from src.chunking.strategies import (
    fixed_size_split,
    recursive_split,
    semantic_split,
    hierarchical_split,
    table_aware_split,
    _split_sentences,
    _cosine_sim,
)
from src.embeddings.embedder import get_embeddings
from src.ingestion.loader import load_document, cleanup_temp_file

WEIGHTS = {"coherence": 0.45, "boundary": 0.35, "efficiency": 0.20}

_CLEAN_BOUNDARY_RE = re.compile(
    r'[.!?"\')\]]\s*$'
)  # ends with sentence punctuation (+ optional closing quote/bracket)


def _boundary_quality(chunks) -> float:
    """
    Fraction of chunks that end at a natural boundary (sentence-ending
    punctuation) rather than being cut off mid-word/mid-sentence.
    fixed_size will score low here almost by definition, since it slices
    at a raw character offset with no awareness of where words end.
    """
    if not chunks:
        return 0.0
    clean = sum(1 for c in chunks if _CLEAN_BOUNDARY_RE.search(c.page_content.strip()))
    return clean / len(chunks)


def _semantic_coherence(chunks, embeddings):
    scores = []
    for c in chunks:
        sentences = _split_sentences(c.page_content)
        if len(sentences) < 2:
            continue
        vectors = embeddings.embed_documents(sentences)
        sims = [
            _cosine_sim(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)
        ]
        if sims:
            scores.append(sum(sims) / len(sims))
    return sum(scores) / len(scores) if scores else 0.0


def _evaluate(chunks, embeddings):
    lens = [len(c.page_content) for c in chunks] or [0]
    return {
        "chunk_count": len(chunks),
        "avg_len": round(statistics.mean(lens), 1),
        "std_len": round(statistics.pstdev(lens), 1) if len(lens) > 1 else 0.0,
        "min_len": min(lens),
        "max_len": max(lens),
        "semantic_coherence": round(_semantic_coherence(chunks, embeddings), 4),
        "boundary_quality": round(_boundary_quality(chunks), 4),
    }


def _normalize(values, higher_is_better=True):
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0] * len(values)
    if higher_is_better:
        return [(v - lo) / (hi - lo) for v in values]
    return [1 - (v - lo) / (hi - lo) for v in values]


def _rank(results: dict) -> dict:
    names = list(results.keys())
    coherence = _normalize(
        [results[n]["semantic_coherence"] for n in names], higher_is_better=True
    )
    boundary = _normalize(
        [results[n]["boundary_quality"] for n in names], higher_is_better=True
    )
    efficiency = _normalize(
        [results[n]["chunk_count"] for n in names], higher_is_better=False
    )

    scored = {}
    for i, n in enumerate(names):
        scored[n] = round(
            WEIGHTS["coherence"] * coherence[i]
            + WEIGHTS["boundary"] * boundary[i]
            + WEIGHTS["efficiency"] * efficiency[i],
            4,
        )
    return dict(sorted(scored.items(), key=lambda kv: kv[1], reverse=True))


def main():
    if len(sys.argv) < 2:
        print("Usage: python compare_chunking.py path/to/document.pdf")
        sys.exit(1)

    path = sys.argv[1]
    with open(path, "rb") as f:
        file_bytes = f.read()
    filename = path.replace("\\", "/").split("/")[-1]

    documents, temp_path, suffix, loader_used, loader_reason = load_document(
        file_bytes, filename
    )
    try:
        documents = clean_documents(documents)
        chunk_size, chunk_overlap = get_chunk_params(documents)
        embeddings = get_embeddings()

        profile = profile_document(documents)
        print(f"\nDocument: {filename}")
        print(f"Loader: {loader_used} -- {loader_reason}")
        print(f"Profile: {profile['reason']}")
        print(f"Auto-picked strategy: {profile['strategy']}")
        print(
            f"chunk_size={chunk_size}, chunk_overlap={chunk_overlap} (used by size-based strategies)\n"
        )

        strategies = {
            "fixed_size": fixed_size_split(documents, chunk_size, chunk_overlap),
            "recursive": recursive_split(documents, chunk_size, chunk_overlap),
            "semantic": semantic_split(
                documents, embeddings, chunk_size, chunk_overlap
            ),
            "hierarchical": hierarchical_split(documents, chunk_size, chunk_overlap),
            "table_aware": table_aware_split(documents, chunk_size, chunk_overlap),
        }

        results = {
            name: _evaluate(chunks, embeddings) for name, chunks in strategies.items()
        }

        all_boundary_zero = all(r["boundary_quality"] == 0.0 for r in results.values())
        all_coherence_zero = all(
            r["semantic_coherence"] == 0.0 for r in results.values()
        )
        if all_boundary_zero and all_coherence_zero:
            print(
                "\n⚠️  WARNING: boundary_quality and semantic_coherence are 0.0 for EVERY "
                "strategy. Both metrics rely on detecting sentence boundaries -- this usually "
                "means the extracted text has little/no normal sentence punctuation (common "
                "with OCR'd scans, tables, forms, or code). With both at 0, ranking degenerates "
                "to chunk-count alone, which favors whichever strategy happens to produce the "
                "fewest chunks -- NOT a real quality signal. Don't trust 'best overall' below; "
                "judge by eye instead (open chunking_comparison_report.json and read a few "
                "chunks from each strategy).\n"
            )

        ranking = _rank(results)

        header = f"{'Strategy':<14}{'Chunks':<8}{'AvgLen':<9}{'Boundary':<10}{'Coherence':<11}{'Score':<8}"
        print(header)
        print("-" * len(header))
        for name, score in ranking.items():
            r = results[name]
            marker = "  <- auto-picked" if name == profile["strategy"] else ""
            print(
                f"{name:<14}{r['chunk_count']:<8}{r['avg_len']:<9}{r['boundary_quality']:<10}"
                f"{r['semantic_coherence']:<11}{score:<8}{marker}"
            )

        winner = next(iter(ranking))
        print(f"\nBest overall for this document: {winner}")
        if winner != profile["strategy"]:
            print(
                f"(Note: differs from the auto-picked '{profile['strategy']}' -- "
                f"consider adjusting the thresholds in src/chunking/profiler.py)"
            )

        report = {
            "document": filename,
            "profile": profile,
            "results": results,
            "ranking": ranking,
        }
        with open("chunking_comparison_report.json", "w") as f:
            json.dump(report, f, indent=2)
        print("\nFull report saved to chunking_comparison_report.json")
    finally:
        cleanup_temp_file(temp_path)


if __name__ == "__main__":
    main()
