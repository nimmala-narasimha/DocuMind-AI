
from io import BytesIO
from pathlib import Path

import pymupdf
from docx import Document


def load_document(file_bytes: bytes, filename: str) -> list[dict]:
    """
    Extract text from PDF or DOCX documents.

    Returns text records with source filename and page metadata.
    """

    extension = Path(filename).suffix.lower()
    records = []

    if extension == ".pdf":
        with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()

                if text:
                    records.append({
                        "text": text,
                        "source": filename,
                        "page": page_number,
                    })

    elif extension == ".docx":
        document = Document(BytesIO(file_bytes))

        text = "\n".join(
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )

        if text:
            records.append({
                "text": text,
                "source": filename,
                "page": None,
            })

    else:
        raise ValueError("Only PDF and DOCX files are supported.")

    if not records:
        raise ValueError(
            "No readable text found. The document may be empty "
            "or contain scanned images."
        )

    return records
