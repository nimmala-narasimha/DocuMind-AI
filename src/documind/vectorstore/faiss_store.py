
import json
from pathlib import Path

import faiss
import numpy as np


class FAISSVectorStore:
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents = []

    def add_documents(
        self,
        chunks: list[dict],
        embeddings: np.ndarray,
    ):
        if len(chunks) == 0:
            raise ValueError("No document chunks provided.")

        vectors = np.asarray(embeddings, dtype="float32")

        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError("Embedding dimensions do not match.")

        if len(chunks) != len(vectors):
            raise ValueError("Chunks and embeddings count must match.")

        self.index.add(vectors)
        self.documents.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4):
        if self.index.ntotal == 0:
            return []

        query = np.asarray(query_embedding, dtype="float32").reshape(1, -1)

        if query.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension does not match.")

        scores, indices = self.index.search(
            query,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            results.append({
                **self.documents[index],
                "score": float(score),
            })

        return results

    def save(self, directory: str | Path):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(directory / "index.faiss"),
        )

        with open(directory / "documents.json", "w", encoding="utf-8") as file:
            json.dump(self.documents, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: str | Path):
        directory = Path(directory)

        index = faiss.read_index(str(directory / "index.faiss"))

        with open(directory / "documents.json", "r", encoding="utf-8") as file:
            documents = json.load(file)

        store = cls(dimension=index.d)
        store.index = index
        store.documents = documents

        return store
