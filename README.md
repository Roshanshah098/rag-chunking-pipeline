# RAG Chunking Test

A document ingestion pipeline for RAG that adapts to what you throw at it —
instead of using the same loader and chunking strategy for every file, it
looks at each document first (Is it mostly tables? Scanned images? Plain
prose?) and picks the right approach automatically.

## Why

Most RAG pipelines use one PDF loader and one chunking strategy for
everything. That breaks down fast:

- A scanned report has no real text layer — plain extraction gets you nothing.
- A spec sheet is mostly tables — naive chunking slices rows in half.
- A narrative doc has real headings — a blind character-count splitter ignores them.

This project checks each document's properties first, then routes it to the
loader and chunking strategy that actually fits.

## How it works

```
Upload → Profile the file → Pick a loader → Clean text → Pick a chunk
size → Profile the content → Pick a chunking strategy → Embed → Store
```

**Loader selection (PDF):**
| Document looks like | Loader used |
|---|---|
| Mostly tables | `pymupdf4llm` (keeps tables as markdown) |
| Very little extractable text (likely scanned) | `pymupdf4llm` + auto-OCR via Tesseract |
| Normal text | `pypdf` (fast, cheap) |

**Loader selection (DOCX):**
| Document looks like | Loader used |
|---|---|
| Has real tables | `mammoth` (converts to markdown, tables intact) |
| Plain text | `docx2txt` |

**Chunking strategy** — picked in this order, first match wins:

1. Lots of markdown table rows → `table_aware` (never splits a table mid-row)
2. Clear heading structure → `hierarchical`
3. Long doc, no headings → `semantic` (splits at topic shifts)
4. Everything else → `recursive` (solid cheap default)

Corrupt or unreadable files return a clean error instead of crashing the app.

## Project layout

```
src/
  ingestion/   → loads files, picks the right loader per document
  chunking/    → cleans text, picks the right chunking strategy
  embeddings/  → shared embedding model
  vectordb/    → per-thread Chroma vector store
  retrieval/   → builds the retriever
  llm/         → Groq client (Q&A — not wired into the API yet)
  api/         → FastAPI routes (POST /ingest)
compare_chunking.py  → standalone tool to test strategies on a real file
```

## Getting started

```bash
pip install -r requirements.txt
```

You'll also need **Tesseract OCR** installed separately (it's not a Python
package) — only needed for scanned/image PDFs:

- Windows: https://github.com/UB-Mannheim/tesseract/wiki
- Check it worked: `tesseract --version`

Then:

```bash
cp .env.example .env    # add your GROQ_API_KEY if using the Q&A pieces
python main.py
```

First upload will download the embedding model (~90MB), one time only.

## Using it

Go to `http://127.0.0.1:8000/docs` and try the `POST /ingest` endpoint, or:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -F "thread_id=my-thread" \
  -F "file=@document.pdf"
```

You'll get back which loader and chunking strategy were used, and why:

```json
{
  "loader_used": "pymupdf4llm",
  "loader_reason": "75% of sampled pages contain a detected table...",
  "chunking_strategy": "table_aware",
  "chunking_reason": "73.8% of lines are markdown table rows...",
  "chunks": 12
}
```

Want to sanity-check the chunking choice on a specific file before trusting it?

```bash
python compare_chunking.py path/to/document.pdf
```

## Good to know

- Ingesting the same `thread_id` twice replaces that thread's data — it's not additive.
- The Q&A/LLM pieces exist in the code but aren't hooked up to an endpoint yet — only `/ingest` is live.
- `compare_chunking.py`'s scoring can get unreliable on heavily OCR'd documents (it relies on sentence punctuation, which OCR'd tables often don't have) — it'll warn you when that happens.

## Roadmap

- [ ] Wire up a `/query` endpoint for actual Q&A
- [ ] Persist ingestion metadata to a real database
- [ ] Offline/cached embedding model option
