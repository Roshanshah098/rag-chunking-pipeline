import os
import shutil
import gc

from langchain_chroma import Chroma

from src.config import get_config

CHROMA_BASE_DIR = get_config()["chroma_base_dir"]

# in-memory registries, keyed by thread_id
_THREAD_VECTORSTORES = {}
_THREAD_RETRIEVERS = {}
_THREAD_METADATA = {}


def _release_chroma(thread_id: str):
    """Drop any live handle to a thread's Chroma store before wiping it (Windows file-lock safe)."""
    vs = _THREAD_VECTORSTORES.pop(thread_id, None)
    if vs is not None:
        del vs
    _THREAD_RETRIEVERS.pop(thread_id, None)
    gc.collect()


def _safe_rmtree(path: str):
    try:
        shutil.rmtree(path)
    except OSError:
        pass


def build_vectorstore(chunks, embeddings, thread_id: str):
    persist_dir = os.path.join(CHROMA_BASE_DIR, str(thread_id))

    # release any existing handle + wipe old store for this thread
    _release_chroma(str(thread_id))
    if os.path.exists(persist_dir):
        _safe_rmtree(persist_dir)

    vector_store = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=persist_dir,
    )
    return vector_store
