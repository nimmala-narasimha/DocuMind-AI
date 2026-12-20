
import pytest
from io import BytesIO

from docx import Document

from src.documind.ingestion.document_loader import load_document


def create_test_docx():
    document = Document()
    document.add_paragraph("DocuMind AI test document.")
    document.add_paragraph("This document tests text extraction.")
    
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_load_docx_success():
    file_bytes = create_test_docx()

    records = load_document(file_bytes, "test.docx")

    assert len(records) == 1
    assert records[0]["source"] == "test.docx"
    assert records[0]["page"] is None
    assert "DocuMind AI test document." in records[0]["text"]


def test_unsupported_file_format():
    with pytest.raises(ValueError):
        load_document(b"test content", "test.txt")


def test_empty_docx():
    document = Document()
    buffer = BytesIO()
    document.save(buffer)

    with pytest.raises(ValueError):
        load_document(buffer.getvalue(), "empty.docx")
