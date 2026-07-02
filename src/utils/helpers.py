# Helper functions and common utilities.
import json
import logging
import os

logger = logging.getLogger(__name__)

# Where ingest metadata is persisted until a real DB layer is wired up.
_METADATA_STORE_PATH = os.path.join("chroma_store", "_ingest_metadata.json")


def _save_doc_to_db(thread_id: str, filename: str, suffix: str, meta: dict, file_bytes: bytes):
    """
    Persist uploaded-doc metadata to a simple local JSON store by default,
    so ingestion succeeds out of the box.

    To wire this up to a real DB (Postgres/etc.), replace the body below —
    the function signature stays the same, so nothing else needs to change.
    """
    try:
        os.makedirs(os.path.dirname(_METADATA_STORE_PATH), exist_ok=True)

        store = {}
        if os.path.exists(_METADATA_STORE_PATH):
            with open(_METADATA_STORE_PATH, "r", encoding="utf-8") as f:
                store = json.load(f)

        store[str(thread_id)] = {
            "filename": filename,
            "suffix": suffix,
            "size_bytes": len(file_bytes),
            **meta,
        }

        with open(_METADATA_STORE_PATH, "w", encoding="utf-8") as f:
            json.dump(store, f, indent=2)

        logger.info("Saved ingest metadata for thread_id=%s (%s)", thread_id, filename)
    except Exception:
        # Never let metadata persistence take down the ingest request.
        logger.exception("Failed to persist ingest metadata for thread_id=%s", thread_id)
