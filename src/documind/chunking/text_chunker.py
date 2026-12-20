
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    records: list[dict],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[dict]:

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = []

    for record in records:
        text = record["text"].strip()

        if not text:
            continue

        pieces = splitter.split_text(text)

        for index, piece in enumerate(pieces):
            chunks.append({
                "text": piece,
                "source": record["source"],
                "page": record.get("page"),
                "chunk_index": index,
            })

    return chunks
