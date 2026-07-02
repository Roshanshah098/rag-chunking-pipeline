from src.ingestion.pipeline import ingest_document


def test_ingest_rejects_empty_bytes():
    try:
        ingest_document(b"", "test-thread", filename="doc.pdf")
        assert False, "should have raised ValueError"
    except ValueError:
        assert True


def test_ingest_rejects_unsupported_type():
    try:
        ingest_document(b"hello", "test-thread", filename="doc.txt")
        assert False, "should have raised ValueError"
    except ValueError:
        assert True
