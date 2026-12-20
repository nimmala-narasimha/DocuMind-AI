
from src.documind.chunking.text_chunker import split_documents


def test_chunking_creates_chunks():
    records = [
        {
            "text": "DocuMind AI " * 200,
            "source": "sample.pdf",
            "page": 1,
        }
    ]

    chunks = split_documents(records)

    assert len(chunks) > 1


def test_chunk_metadata_is_preserved():
    records = [
        {
            "text": "This is a document testing metadata preservation.",
            "source": "sample.pdf",
            "page": 2,
        }
    ]

    chunks = split_documents(records)

    assert chunks[0]["source"] == "sample.pdf"
    assert chunks[0]["page"] == 2
    assert chunks[0]["chunk_index"] == 0


def test_empty_records():
    chunks = split_documents([])

    assert chunks == []


def test_invalid_overlap():
    records = [{"text": "Testing", "source": "test.pdf", "page": 1}]

    try:
        split_documents(records, chunk_size=100, chunk_overlap=100)
        assert False, "Expected ValueError"
    except ValueError:
        assert True
