
from src.documind.embeddings.embedding_engine import EmbeddingEngine
from src.documind.vectorstore.faiss_store import FAISSVectorStore


class DocumentRetriever:

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        vector_store: FAISSVectorStore,
    ):
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store

    def retrieve(self, question: str, top_k: int = 4) -> list[dict]:

        if not question.strip():
            raise ValueError("Please enter a question.")

        query_embedding = self.embedding_engine.encode([question])

        results = self.vector_store.search(
            query_embedding,
            top_k=top_k,
        )

        return results
