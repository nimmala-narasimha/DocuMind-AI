
from src.documind.ingestion.document_loader import load_document
from src.documind.chunking.text_chunker import split_documents
from src.documind.embeddings.embedding_engine import EmbeddingEngine
from src.documind.vectorstore.faiss_store import FAISSVectorStore


class DocumentIngestionPipeline:

    def __init__(self):
        self.embedding_engine = EmbeddingEngine()
        self.vector_store = FAISSVectorStore()

    def ingest(self, file_bytes: bytes, filename: str):
        # Step 1: Extract document text
        records = load_document(file_bytes, filename)

        # Step 2: Split text into chunks
        chunks = split_documents(records)

        if not chunks:
            raise ValueError("No usable text chunks found.")

        # Step 3: Generate embeddings
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_engine.encode(texts)

        # Step 4: Store embeddings in FAISS
        self.vector_store.add_documents(chunks, embeddings)

        return {
            "filename": filename,
            "pages_extracted": len(records),
            "chunks_created": len(chunks),
            "vectors_stored": self.vector_store.index.ntotal,
            "vector_store": self.vector_store,
        }
