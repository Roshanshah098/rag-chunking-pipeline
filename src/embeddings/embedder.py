from langchain_huggingface import HuggingFaceEmbeddings

_EMBEDDINGS = None


def get_embeddings(model_name: str = "all-MiniLM-L6-v2"):
    """
    Lazily builds a single shared embeddings instance (avoid reloading
    the model on every ingest call).
    """
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = HuggingFaceEmbeddings(model_name=model_name)
    return _EMBEDDINGS
