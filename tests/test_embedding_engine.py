
import numpy as np
import pytest

from src.documind.embeddings.embedding_engine import EmbeddingEngine


@pytest.fixture(scope="module")
def engine():
    return EmbeddingEngine()


def test_embedding_output_shape(engine):
    vectors = engine.encode([
        "Python is a programming language.",
        "Artificial intelligence is growing."
    ])

    assert vectors.shape == (2, 384)


def test_embedding_data_type(engine):
    vectors = engine.encode(["DocuMind AI testing"])

    assert vectors.dtype == np.float32


def test_embeddings_are_normalized(engine):
    vectors = engine.encode(["Python programming"])

    norms = np.linalg.norm(vectors, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)


def test_empty_input(engine):
    with pytest.raises(ValueError):
        engine.encode([])
