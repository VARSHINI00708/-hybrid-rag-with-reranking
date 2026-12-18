"""
Shared domain data models for the Hybrid RAG pipeline.

Keeping these dataclasses in a dedicated module prevents circular imports
between ingestion, storage, retrieval, reranking, generation, and the UI.
"""

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class PageContent:
    """Represents cleaned text extracted from a single logical page or section."""

    page_number: int
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    """Represents a validated and extracted source document before chunking."""

    doc_id: str
    filename: str
    file_extension: str
    file_hash: str
    file_size_bytes: int
    pages: list[PageContent]


@dataclass
class Chunk:
    """
    A single text chunk with consistent identifiers and provenance metadata.

    Both Qdrant (dense vectors) and BM25 (sparse keyword index) store the exact
    same `chunk_id` and `doc_id` so Reciprocal Rank Fusion (RRF) can match and
    deduplicate hits across retrieval methods reliably.
    """

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    char_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        """Serialize chunk fields into a flat JSON/Qdrant payload dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "char_count": self.char_count,
            **self.metadata,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "Chunk":
        """Reconstruct a Chunk from a stored Qdrant payload or serialized dict."""
        known_keys = {
            "chunk_id",
            "doc_id",
            "filename",
            "page_number",
            "chunk_index",
            "text",
            "char_count",
        }
        extra_meta = {k: v for k, v in payload.items() if k not in known_keys}
        text = str(payload.get("text", ""))
        return cls(
            chunk_id=str(payload["chunk_id"]),
            doc_id=str(payload["doc_id"]),
            filename=str(payload["filename"]),
            page_number=int(payload.get("page_number", 1)),
            chunk_index=int(payload.get("chunk_index", 0)),
            text=text,
            char_count=int(payload.get("char_count", len(text))),
            metadata=extra_meta,
        )


@dataclass
class SearchResult:
    """
    A retrieved candidate chunk along with per-stage rankings and scores.

    Important architectural rule: We NEVER mix raw cosine similarity (0..1)
    with unbounded BM25 scores or cross-encoder logits directly. Each stage
    records its own dedicated score and rank fields.
    """

    chunk: Chunk
    score: float
    rank: int
    source: Literal["semantic", "bm25", "rrf", "reranker"]
    semantic_score: float | None = None
    semantic_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None


@dataclass
class DocumentRecord:
    """Metadata persisted in the document registry for UI listing & deduplication."""

    doc_id: str
    filename: str
    file_extension: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    ingested_at: str
    stored_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "file_extension": self.file_extension,
            "file_hash": self.file_hash,
            "file_size_bytes": self.file_size_bytes,
            "page_count": self.page_count,
            "chunk_count": self.chunk_count,
            "ingested_at": self.ingested_at,
            "stored_path": self.stored_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentRecord":
        return cls(
            doc_id=str(data["doc_id"]),
            filename=str(data["filename"]),
            file_extension=str(data["file_extension"]),
            file_hash=str(data["file_hash"]),
            file_size_bytes=int(data["file_size_bytes"]),
            page_count=int(data["page_count"]),
            chunk_count=int(data["chunk_count"]),
            ingested_at=str(data["ingested_at"]),
            stored_path=str(data["stored_path"]),
        )


@dataclass
class GenerationResult:
    """Structured response produced by the LLM client or development fallback."""

    answer: str
    citations: list[dict[str, Any]]
    provider: str
    model_name: str
    is_fallback: bool
    supported_by_context: bool
    prompt_used: str = ""
    error_message: str | None = None


@dataclass
class QueryPipelineResult:
    """Full observable trace of a single query across every RAG stage."""

    query: str
    semantic_results: list[SearchResult]
    bm25_results: list[SearchResult]
    rrf_results: list[SearchResult]
    reranked_results: list[SearchResult]
    final_context: list[SearchResult]
    generation: GenerationResult
    timings_ms: dict[str, float] = field(default_factory=dict)
