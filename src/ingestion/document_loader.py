"""
Document loader and text cleaner for PDF, DOCX, and TXT files.

Educational Notes:
- PDFs are parsed page-by-page using PyMuPDF (`fitz`) so each chunk retains
  its true page number for accurate user citations.
- DOCX files do not store fixed page numbers natively; we group paragraphs into
  logical sections (or treat the document as page 1 / ~3000-char virtual pages)
  so citations remain helpful and predictable.
- Security & Robustness: We validate extensions, reject empty or oversized files,
  detect corrupted archives/PDFs cleanly, and compute a SHA-256 content hash
  to prevent accidental duplicate ingestion.
"""

import hashlib
import io
import re
from pathlib import Path
from typing import BinaryIO

import fitz  # PyMuPDF
from docx import Document as DocxDocument

from src.models import LoadedDocument, PageContent


class DocumentValidationError(ValueError):
    """Raised when an uploaded or local document fails validation or parsing."""


def clean_extracted_text(text: str) -> str:
    """
    Normalize raw extracted text while preserving paragraph structure.

    Why clean text before chunking?
    PDF extractors often emit stray control characters, hyphenated line wraps,
    and irregular spacing that hurt both BM25 tokenization and embedding quality.
    """
    if not text:
        return ""

    # Remove null bytes and non-printable control chars (except \n and \t)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Normalize Windows/Mac line endings to Unix \n
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words broken across PDF line-wraps: "architec-\nture" -> "architecture"
    cleaned = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", cleaned)
    # Collapse horizontal whitespace (spaces/tabs) per line
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    # Trim trailing/leading spaces around newlines
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    # Collapse 3+ consecutive newlines to a single paragraph break (\n\n)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class DocumentLoader:
    """Validates and extracts structured text from PDF, DOCX, and TXT files."""

    def __init__(
        self,
        allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt"),
        max_file_size_bytes: int = 25 * 1024 * 1024,
    ) -> None:
        self.allowed_extensions = tuple(ext.lower() for ext in allowed_extensions)
        self.max_file_size_bytes = max_file_size_bytes

    def load_from_path(self, file_path: Path | str) -> LoadedDocument:
        """Load and validate a document from disk."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise DocumentValidationError(f"File not found: {path.name}")

        raw_bytes = path.read_bytes()
        return self.load_from_bytes(filename=path.name, raw_bytes=raw_bytes)

    def load_from_stream(self, filename: str, stream: BinaryIO) -> LoadedDocument:
        """Load and validate a document from an uploaded binary stream."""
        raw_bytes = stream.read()
        return self.load_from_bytes(filename=filename, raw_bytes=raw_bytes)

    def load_from_bytes(self, filename: str, raw_bytes: bytes) -> LoadedDocument:
        """
        Validate extension, size, and extract cleaned pages from raw file bytes.
        """
        safe_name = Path(filename).name.strip()
        if not safe_name:
            raise DocumentValidationError("Filename cannot be empty.")

        ext = Path(safe_name).suffix.lower()
        if ext not in self.allowed_extensions:
            allowed_str = ", ".join(self.allowed_extensions)
            raise DocumentValidationError(
                f"Unsupported file format '{ext or '(none)'}' for '{safe_name}'. "
                f"Allowed formats: {allowed_str}."
            )

        file_size = len(raw_bytes)
        if file_size == 0:
            raise DocumentValidationError(f"File '{safe_name}' is empty (0 bytes).")

        if file_size > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / (1024 * 1024)
            actual_mb = file_size / (1024 * 1024)
            raise DocumentValidationError(
                f"File '{safe_name}' ({actual_mb:.2f} MB) exceeds maximum allowed "
                f"size of {max_mb:.1f} MB."
            )

        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        # Deterministic doc_id tied to content hash guarantees identical IDs across
        # Qdrant and BM25 and allows reliable duplicate detection.
        doc_id = f"doc_{file_hash[:16]}"

        if ext == ".pdf":
            pages = self._extract_pdf(safe_name, raw_bytes)
        elif ext == ".docx":
            pages = self._extract_docx(safe_name, raw_bytes)
        elif ext == ".txt":
            pages = self._extract_txt(safe_name, raw_bytes)
        else:
            raise DocumentValidationError(f"Unsupported extension: {ext}")

        non_empty_pages = [p for p in pages if p.text.strip()]
        if not non_empty_pages:
            raise DocumentValidationError(
                f"No extractable text found in '{safe_name}'. "
                "If this is a scanned PDF without embedded text, OCR is required."
            )

        return LoadedDocument(
            doc_id=doc_id,
            filename=safe_name,
            file_extension=ext,
            file_hash=file_hash,
            file_size_bytes=file_size,
            pages=non_empty_pages,
        )

    def _extract_pdf(self, filename: str, raw_bytes: bytes) -> list[PageContent]:
        """Extract text page-by-page using PyMuPDF."""
        pages: list[PageContent] = []
        try:
            with fitz.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
                if pdf_doc.is_encrypted and not pdf_doc.authenticate(""):
                    raise DocumentValidationError(
                        f"PDF '{filename}' is password-protected and cannot be read."
                    )
                for idx, page in enumerate(pdf_doc, start=1):
                    raw_text = page.get_text("text")
                    cleaned = clean_extracted_text(raw_text)
                    if cleaned:
                        pages.append(PageContent(page_number=idx, text=cleaned))
        except DocumentValidationError:
            raise
        except Exception as exc:
            raise DocumentValidationError(
                f"Failed to parse PDF '{filename}' (corrupted or invalid PDF): {exc}"
            ) from exc
        return pages

    def _extract_docx(self, filename: str, raw_bytes: bytes) -> list[PageContent]:
        """
        Extract paragraphs and table text from a DOCX archive.

        DOCX files don't store rendered page numbers, so we extract all paragraphs
        and tables in reading order as page 1 (or split logically every ~3000 chars
        if very long, keeping page_number accurate to section order).
        """
        try:
            doc = DocxDocument(io.BytesIO(raw_bytes))
            blocks: list[str] = []

            for para in doc.paragraphs:
                text = para.text.strip()
                if text:
                    blocks.append(text)

            for table in doc.tables:
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        blocks.append(" | ".join(row_cells))

            full_text = clean_extracted_text("\n\n".join(blocks))
            if not full_text:
                return []
            return [PageContent(page_number=1, text=full_text)]
        except Exception as exc:
            raise DocumentValidationError(
                f"Failed to parse DOCX '{filename}' (corrupted or invalid DOCX): {exc}"
            ) from exc

    def _extract_txt(self, filename: str, raw_bytes: bytes) -> list[PageContent]:
        """Decode plain text files with UTF-8 first, then common Windows/Latin fallbacks."""
        # Reject obvious binary files containing null bytes
        if b"\x00" in raw_bytes:
            raise DocumentValidationError(
                f"File '{filename}' appears to contain binary data, not plain text."
            )

        decoded: str | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if decoded is None:
            raise DocumentValidationError(
                f"Could not decode text file '{filename}' using supported encodings."
            )

        cleaned = clean_extracted_text(decoded)
        if not cleaned:
            return []
        return [PageContent(page_number=1, text=cleaned)]
