import os
import tempfile

import mammoth
import pymupdf4llm
from bs4 import BeautifulSoup
from langchain_community.document_loaders import (
    PyPDFLoader,
    PyMuPDFLoader,
    Docx2txtLoader,
)
from langchain_core.documents import Document
from markdownify import markdownify

from src.config import get_config
from src.ingestion.docx_profiler import profile_docx
from src.ingestion.loader_profiler import profile_pdf

SUPPORTED_EXTENSIONS = get_config()["supported_extensions"]


def _load_mammoth_markdown(path: str) -> list:
    """DOCX -> HTML (mammoth, preserves tables) -> markdown (consistent table
    format with pymupdf4llm's PDF output, so downstream chunking can treat
    both the same way)."""
    with open(path, "rb") as f:
        result = mammoth.convert_to_html(f)
    soup = BeautifulSoup(result.value, "html.parser")
    md_text = markdownify(str(soup), heading_style="ATX")
    return [Document(page_content=md_text, metadata={"source": path})]


_PDF_LOADER_FUNCS = {
    "pypdf": lambda path: PyPDFLoader(path).load(),
    "pymupdf": lambda path: PyMuPDFLoader(path).load(),
    "pymupdf4llm": lambda path: [
        Document(page_content=pymupdf4llm.to_markdown(path), metadata={"source": path})
    ],
}

_DOCX_LOADER_FUNCS = {
    "docx2txt": lambda path: Docx2txtLoader(path).load(),
    "mammoth": _load_mammoth_markdown,
}


def load_document(
    file_bytes: bytes, filename: str = "document", loader_override: str = None
):
    """
    Takes raw file bytes (upload), writes to a temp file, profiles it, and
    loads it with the loader that best matches its content:

      PDF:  profile_pdf()  -> "pypdf" (plain text) | "pymupdf4llm" (tables /
            sparse-text-likely-scanned, falls back to OCR internally when
            needed) | "pymupdf" (layout-aware, manual override only)
      DOCX: profile_docx() -> "docx2txt" (plain text, original default) |
            "mammoth" (has real tables -> converts to markdown so table
            rows/cells survive instead of being dropped)

    Pass `loader_override` to force a specific loader by name instead of
    auto-profiling (must be a key in _PDF_LOADER_FUNCS / _DOCX_LOADER_FUNCS
    matching the file's extension).

    Returns: (documents, temp_path, suffix, loader_used, loader_reason)
    """
    if not file_bytes:
        raise ValueError("No bytes received.")

    suffix = os.path.splitext(filename)[-1].lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{suffix}'. Use PDF or DOCX.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(file_bytes)
        temp_path = f.name

    if suffix == ".pdf":
        funcs, profile_fn = _PDF_LOADER_FUNCS, profile_pdf
    else:
        funcs, profile_fn = _DOCX_LOADER_FUNCS, profile_docx

    loader_used = loader_override
    profile = None
    if loader_used is None:
        profile = profile_fn(temp_path)
        loader_used = profile["loader"]

    if loader_used not in funcs:
        raise ValueError(
            f"Unknown loader '{loader_used}' for '{suffix}'. Options: {list(funcs)}"
        )

    documents = funcs[loader_used](temp_path)
    loader_reason = profile["reason"] if profile else "manually specified"

    return documents, temp_path, suffix, loader_used, loader_reason


def cleanup_temp_file(temp_path: str):
    try:
        os.remove(temp_path)
    except OSError:
        pass
