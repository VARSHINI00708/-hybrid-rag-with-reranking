"""
Boundary-aware sliding-window text chunker.

Educational Notes:
Why chunk documents instead of embedding entire files?
1. Transformer models have fixed context/token limits (`all-MiniLM-L6-v2` truncates
   after 256 WordPiece tokens, roughly 1000-1200 characters).
2. Fine-grained chunks keep embeddings focused on one topic at a time, avoiding
   "semantic dilution" where unrelated sections average out into a vague vector.
3. Overlap (`chunk_overlap`) prevents answers from getting cut in half across
   chunk boundaries.
"""

from src.models import Chunk, LoadedDocument


class TextChunker:
    """Splits LoadedDocuments into overlapping chunks with deterministic IDs."""

    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 120) -> None:
        if chunk_size < 50:
            raise ValueError("chunk_size must be at least 50 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: LoadedDocument) -> list[Chunk]:
        """Split all pages of a LoadedDocument into ordered Chunk objects."""
        chunks: list[Chunk] = []
        running_chunk_idx = 0

        for page in document.pages:
            page_slices = self._split_text(page.text)
            for slice_text in page_slices:
                chunk_id = f"{document.doc_id}_p{page.page_number}_c{running_chunk_idx}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        filename=document.filename,
                        page_number=page.page_number,
                        chunk_index=running_chunk_idx,
                        text=slice_text,
                        char_count=len(slice_text),
                        metadata={
                            "file_extension": document.file_extension,
                            "file_hash": document.file_hash,
                        },
                    )
                )
                running_chunk_idx += 1

        return chunks

    def _split_text(self, text: str) -> list[str]:
        """
        Split a single page's text into overlapping slices while preferring natural
        boundaries (paragraph -> sentence -> whitespace) over mid-word cuts.
        """
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        slices: list[str] = []
        start = 0
        text_len = len(cleaned)

        while start < text_len:
            raw_end = min(start + self.chunk_size, text_len)

            if raw_end < text_len:
                end = self._find_best_breakpoint(cleaned, start, raw_end)
            else:
                end = raw_end

            piece = cleaned[start:end].strip()
            if piece:
                slices.append(piece)

            if end >= text_len:
                break

            # Advance start by (end - overlap), guaranteeing forward progress of >= 1 char
            next_start = max(start + 1, end - self.chunk_overlap)
            # Snap next_start forward past leading whitespace/partial word if overlapping
            if next_start > start and next_start < text_len:
                while next_start < end and not cleaned[next_start - 1].isspace():
                    next_start += 1
                if next_start >= end:
                    # Fallback if a single token exceeded chunk_overlap
                    next_start = max(start + 1, end - self.chunk_overlap)
                while next_start < text_len and cleaned[next_start].isspace():
                    next_start += 1

            start = next_start

        return slices

    def _find_best_breakpoint(self, text: str, start: int, raw_end: int) -> int:
        """
        Look backwards within the second half of the window for a clean separator:
        paragraph break (\n\n) -> line break (\n) -> sentence end (. ! ?) -> space.
        """
        min_end = start + max(1, self.chunk_size // 2)
        window = text[min_end:raw_end]

        for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
            idx = window.rfind(sep)
            if idx != -1:
                cut = min_end + idx + len(sep)
                if cut > start:
                    return cut

        return raw_end
