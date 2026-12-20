
from sentence_transformers import SentenceTransformer
import numpy as np

from config import EMBEDDING_MODEL


class EmbeddingEngine:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("No text provided for embedding.")

        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return np.asarray(vectors, dtype="float32")
