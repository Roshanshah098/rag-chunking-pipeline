from src.config import get_config, match_tier


def get_retriever_params(chunks):
    """
    k / fetch_k for the MMR retriever, based on chunk count,
    driven by the retriever_tiers list in config.yaml.
    """
    n = len(chunks)

    tiers = get_config()["retriever_tiers"]
    tier = match_tier(tiers, n, "max_chunks")

    return tier["k"], tier["fetch_k"]


def build_retriever(vector_store, k: int, fetch_k: int):
    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": fetch_k},
    )
