
import numpy as np
import pytest

from src.documind.vectorstore.faiss_store import FAISSVectorStore


def test_add_and_search_documents():
    store = FAISSVectorStore(dimension=3)

    chunks = [
        {"text": "Python programming", "source": "python.pdf", "page": 1},
        {"text": "Java programming", "source": "java.pdf", "page": 2},
    ]

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype="float32")

    store.add_documents(chunks, embeddings)

    results = store.search(
        np.array([[1.0, 0.0, 0.0]], dtype="float32"),
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["text"] == "Python programming"
    assert results[0]["source"] == "python.pdf"


def test_empty_search():
    store = FAISSVectorStore(dimension=3)

    results = store.search(
        np.array([[1.0, 0.0, 0.0]], dtype="float32")
    )

    assert results == []


def test_invalid_embedding_dimension():
    store = FAISSVectorStore(dimension=3)

    chunks = [{"text": "Test", "source": "test.pdf"}]
    embeddings = np.array([[1.0, 0.0]], dtype="float32")

    with pytest.raises(ValueError):
        store.add_documents(chunks, embeddings)


def test_save_and_load(tmp_path):
    store = FAISSVectorStore(dimension=3)

    chunks = [
        {"text": "Python AI", "source": "ai.pdf", "page": 1}
    ]

    embeddings = np.array([[1.0, 0.0, 0.0]], dtype="float32")

    store.add_documents(chunks, embeddings)
    store.save(tmp_path)

    loaded_store = FAISSVectorStore.load(tmp_path)

    assert loaded_store.index.ntotal == 1
    assert loaded_store.documents[0]["source"] == "ai.pdf"
