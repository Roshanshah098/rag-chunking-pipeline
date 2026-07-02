import re

from src.config import get_config, match_tier
from src.chunking.profiler import profile_document
from src.chunking.strategies import (
    fixed_size_split,
    recursive_split,
    semantic_split,
    hierarchical_split,
    table_aware_split,
)

_STRATEGY_FUNCS = {
    "fixed_size": lambda docs, size, overlap, emb: fixed_size_split(
        docs, size, overlap
    ),
    "recursive": lambda docs, size, overlap, emb: recursive_split(docs, size, overlap),
    "semantic": lambda docs, size, overlap, emb: semantic_split(
        docs, emb, size, overlap
    ),
    "hierarchical": lambda docs, size, overlap, emb: hierarchical_split(
        docs, size, overlap
    ),
    "table_aware": lambda docs, size, overlap, emb: table_aware_split(
        docs, size, overlap
    ),
}


def clean_text(text: str) -> str:
    # for removing excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # for removing whitespace per line
    text = "\n".join(line.strip() for line in text.splitlines())
    return text.strip()


def clean_documents(documents):
    for doc in documents:
        doc.page_content = clean_text(doc.page_content)
    return documents


def get_chunk_params(documents):
    """
    chunk_size / chunk_overlap based on total doc size (in chars),
    driven by the chunk_tiers list in config.yaml.
    """
    total_chars = sum(len(doc.page_content) for doc in documents)

    tiers = get_config()["chunk_tiers"]
    tier = match_tier(tiers, total_chars, "max_chars")

    return tier["chunk_size"], tier["chunk_overlap"]


def split_documents(
    documents,
    chunk_size: int,
    chunk_overlap: int,
    embeddings=None,
    strategy: str = None,
):
    """
    Splits documents into chunks. If `strategy` isn't given, profiles the
    document and picks one automatically (see src/chunking/profiler.py).

    Returns: (chunks, strategy_used, profile_or_None)
    """
    profile = None
    if strategy is None:
        profile = profile_document(documents)
        strategy = profile["strategy"]

    if strategy not in _STRATEGY_FUNCS:
        raise ValueError(
            f"Unknown chunking strategy '{strategy}'. Options: {list(_STRATEGY_FUNCS)}"
        )

    if strategy == "semantic" and embeddings is None:
        raise ValueError(
            "semantic chunking strategy requires an `embeddings` instance."
        )

    chunks = _STRATEGY_FUNCS[strategy](documents, chunk_size, chunk_overlap, embeddings)
    return chunks, strategy, profile
