"""
Central loader for config.yaml.

Every module that needs a tunable value (chunk sizes, retriever k/fetch_k,
supported file types, storage location) should import from here instead of
hardcoding numbers, so config.yaml is the single source of truth.
"""
import functools
import os

import yaml

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


@functools.lru_cache(maxsize=1)
def get_config() -> dict:
    """
    Load and cache config.yaml. Cached so we only hit disk once per process,
    not on every request. Raises a clear error if the file is missing or
    malformed, rather than failing deep inside whatever code first uses it.
    """
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        raise RuntimeError(f"config.yaml not found at {_CONFIG_PATH}")
    except yaml.YAMLError as e:
        raise RuntimeError(f"config.yaml is not valid YAML: {e}")

    if not config:
        raise RuntimeError("config.yaml is empty")

    return config


def match_tier(tiers: list[dict], value: int, key: str):
    """
    Walk an ordered list of tiers like:
        [{"max_chars": 5000, ...}, {"max_chars": 20000, ...}, {"max_chars": null, ...}]
    and return the first tier where value <= tier[key], or the last tier
    (max_chars: null = catch-all) if none matched.
    """
    for tier in tiers:
        limit = tier.get(key)
        if limit is None or value < limit:
            return tier
    return tiers[-1]
