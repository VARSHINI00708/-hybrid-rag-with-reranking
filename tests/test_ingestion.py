"""Unit tests for document validation, extraction, cleaning, and chunking."""

import io

import fitz
import pytest
from docx import Document as DocxDocument

from src.ingestion.chunker import TextChunker
from src.ingestion.document_loader import (
    DocumentLoader,
    DocumentValidationError,
    clean_extracted_text,
)


def _build_sample_pdf_bytes(pages: list[str]) -> bytes:
    pdf = fitz.open()
    for content in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), content)
    raw = pdf.tobytes()
    pdf.close()
    return raw


def _build_sample_docx_bytes(paragraphs: list[str]) -> bytes:
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_clean_extracted_text_normalizes_hyphenation_and_whitespace() -> None:
    raw = "Hybrid\x00   architec-\nture\r\n\r\n\r\nuses   Qdrant\t\tand BM25.  "
    cleaned = clean_extracted_text(raw)
    assert cleaned == "Hybrid architecture\n\nuses Qdrant and BM25."


def test_loader_accepts_txt_pdf_and_docx() -> None:
    loader = DocumentLoader()

    txt_doc = loader.load_from_bytes("notes.txt", b"Qdrant stores dense vectors.")
    assert txt_doc.file_extension == ".txt"
    assert len(txt_doc.pages) == 1
    assert "Qdrant" in txt_doc.pages[0].text

    pdf_bytes = _build_sample_pdf_bytes(["Page one about BM25.", "Page two about RRF."])
    pdf_doc = loader.load_from_bytes("guide.pdf", pdf_bytes)
    assert pdf_doc.file_extension == ".pdf"
    assert len(pdf_doc.pages) == 2
    assert pdf_doc.pages[0].page_number == 1
    assert pdf_doc.pages[1].page_number == 2

    docx_bytes = _build_sample_docx_bytes(["Cross-encoder reranking improves precision."])
    docx_doc = loader.load_from_bytes("rerank.docx", docx_bytes)
    assert docx_doc.file_extension == ".docx"
    assert len(docx_doc.pages) == 1
    assert "Cross-encoder" in docx_doc.pages[0].text


def test_loader_rejects_invalid_empty_oversized_and_corrupted_files() -> None:
    loader = DocumentLoader(max_file_size_bytes=1024)

    with pytest.raises(DocumentValidationError, match="Unsupported file format"):
        loader.load_from_bytes("data.csv", b"a,b,c")

    with pytest.raises(DocumentValidationError, match="empty"):
        loader.load_from_bytes("empty.txt", b"")

    with pytest.raises(DocumentValidationError, match="exceeds maximum"):
        loader.load_from_bytes("huge.txt", b"x" * 2048)

    with pytest.raises(DocumentValidationError, match="binary"):
        loader.load_from_bytes("bin.txt", b"hello\x00world")

    with pytest.raises(DocumentValidationError, match="corrupted or invalid PDF"):
        loader.load_from_bytes("broken.pdf", b"%PDF-not-really-a-valid-pdf")

    with pytest.raises(DocumentValidationError, match="corrupted or invalid DOCX"):
        loader.load_from_bytes("broken.docx", b"not-a-zip-archive")


def test_chunker_respects_size_overlap_and_metadata() -> None:
    loader = DocumentLoader()
    text = " ".join([f"Sentence number {i} explains Hybrid RAG retrieval." for i in range(40)])
    loaded = loader.load_from_bytes("lecture.txt", text.encode("utf-8"))

    chunker = TextChunker(chunk_size=180, chunk_overlap=40)
    chunks = chunker.chunk_document(loaded)

    assert len(chunks) > 2
    for idx, chunk in enumerate(chunks):
        assert chunk.doc_id == loaded.doc_id
        assert chunk.filename == "lecture.txt"
        assert chunk.page_number == 1
        assert chunk.chunk_index == idx
        assert chunk.chunk_id == f"{loaded.doc_id}_p1_c{idx}"
        assert len(chunk.text) <= 180

    # Verify consecutive chunks share overlapping content
    overlap_words = set(chunks[0].text.split()) & set(chunks[1].text.split())
    assert len(overlap_words) >= 2


def test_chunker_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=30, chunk_overlap=5)
