from src.ingestion.loader import load_document, cleanup_temp_file
from src.chunking.chunker import clean_documents, get_chunk_params, split_documents
from src.embeddings.embedder import get_embeddings
from src.vectordb.vector_store import (
    build_vectorstore,
    _THREAD_VECTORSTORES,
    _THREAD_RETRIEVERS,
    _THREAD_METADATA,
)
from src.retrieval.retriever import get_retriever_params, build_retriever
from src.utils.helpers import _save_doc_to_db


def ingest_document(file_bytes: bytes, thread_id: str, filename: str = None):
    """
    Full ingestion pipeline: load -> clean -> chunk -> embed -> vectordb -> retriever.
    Mirrors the RAG project structure: ingestion/ -> chunking/ -> embeddings/ -> vectordb/ -> retrieval/.
    """
    filename = filename or "document"
    temp_path = None

    try:
        documents, temp_path, suffix, loader_used, loader_reason = load_document(
            file_bytes, filename
        )
        documents = clean_documents(documents)

        embeddings = get_embeddings()

        chunk_size, chunk_overlap = get_chunk_params(documents)
        chunks, strategy_used, profile = split_documents(
            documents, chunk_size, chunk_overlap, embeddings=embeddings
        )

        k, fetch_k = get_retriever_params(chunks)

        vector_store = build_vectorstore(chunks, embeddings, thread_id)
        retriever = build_retriever(vector_store, k, fetch_k)

        meta = {
            "filename": filename,
            "filetype": suffix,
            "loader_used": loader_used,
            "loader_reason": loader_reason,
            "documents": len(documents),
            "chunks": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunking_strategy": strategy_used,
            "chunking_reason": profile["reason"] if profile else "manually specified",
            "k": k,
            "fetch_k": fetch_k,
        }

        _THREAD_VECTORSTORES[str(thread_id)] = vector_store
        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = meta
        _save_doc_to_db(str(thread_id), filename, suffix, meta, file_bytes)

        return meta
    finally:
        if temp_path:
            cleanup_temp_file(temp_path)
