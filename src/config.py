"""
Centralized configuration loader for Hybrid RAG with Re-ranking.

Separating configuration from implementation ensures:
1. Multi-PC portability: paths and service hosts come from environment variables.
2. Security: API keys are never hardcoded in source files.
3. Reproducibility: experiments and UI sliders override `RetrievalConfig` cleanly.
"""

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

# Resolve project root dynamically (two levels up from src/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from project root if present (does not overwrite existing OS env vars)
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _resolve_path(env_var: str, default_relative: str) -> Path:
    """Resolve relative paths against PROJECT_ROOT while preserving explicit absolute paths."""
    raw = os.getenv(env_var, default_relative).strip()
    path = Path(raw)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class RetrievalConfig:
    """Per-query hyperparameters that users can tune in the UI or evaluation."""

    semantic_top_k: int = 10
    bm25_top_k: int = 10
    rrf_k: int = 60
    rerank_candidates: int = 15
    final_top_k: int = 5
    use_reranker: bool = True

    def validate(self) -> None:
        if self.semantic_top_k < 1:
            raise ValueError("semantic_top_k must be >= 1")
        if self.bm25_top_k < 1:
            raise ValueError("bm25_top_k must be >= 1")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if self.rerank_candidates < 1:
            raise ValueError("rerank_candidates must be >= 1")
        if self.final_top_k < 1:
            raise ValueError("final_top_k must be >= 1")


@dataclass(frozen=True)
class Settings:
    """Application-wide immutable settings loaded from environment variables."""

    # Storage paths
    data_dir: Path
    upload_dir: Path
    bm25_index_path: Path
    doc_registry_path: Path

    # Validation
    max_file_size_mb: int
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt")

    # Chunking
    chunk_size: int = 600
    chunk_overlap: int = 120

    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embedding_device: str = "auto"
    embedding_batch_size: int = 32

    # Qdrant
    qdrant_url: str | None = None
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "hybrid_rag_chunks"
    qdrant_timeout: int = 30

    # Default retrieval settings
    default_retrieval: RetrievalConfig = RetrievalConfig()

    # LLM settings
    llm_provider: str = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 768

    def ensure_directories(self) -> None:
        """Create required local data directories if they do not already exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
        self.doc_registry_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


def load_settings() -> Settings:
    """Load Settings from environment variables with safe, portable defaults."""
    retrieval = RetrievalConfig(
        semantic_top_k=_int_env("SEMANTIC_TOP_K", 10),
        bm25_top_k=_int_env("BM25_TOP_K", 10),
        rrf_k=_int_env("RRF_K", 60),
        rerank_candidates=_int_env("RERANK_CANDIDATES", 15),
        final_top_k=_int_env("FINAL_TOP_K", 5),
        use_reranker=True,
    )
    retrieval.validate()

    chunk_size = _int_env("CHUNK_SIZE", 600)
    chunk_overlap = _int_env("CHUNK_OVERLAP", 120)
    if chunk_size < 50:
        raise ValueError("CHUNK_SIZE must be >= 50 characters")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must satisfy 0 <= CHUNK_OVERLAP < CHUNK_SIZE")

    qdrant_url = os.getenv("QDRANT_URL", "").strip() or None

    settings = Settings(
        data_dir=_resolve_path("DATA_DIR", "data"),
        upload_dir=_resolve_path("UPLOAD_DIR", "data/uploads"),
        bm25_index_path=_resolve_path("BM25_INDEX_PATH", "data/indexes/bm25_index.pkl"),
        doc_registry_path=_resolve_path("DOC_REGISTRY_PATH", "data/indexes/documents.json"),
        max_file_size_mb=_int_env("MAX_FILE_SIZE_MB", 25),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip(),
        reranker_model=os.getenv(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ).strip(),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "auto").strip().lower(),
        embedding_batch_size=_int_env("EMBEDDING_BATCH_SIZE", 32),
        qdrant_url=qdrant_url,
        qdrant_host=os.getenv("QDRANT_HOST", "localhost").strip(),
        qdrant_port=_int_env("QDRANT_PORT", 6333),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "hybrid_rag_chunks").strip(),
        qdrant_timeout=_int_env("QDRANT_TIMEOUT", 30),
        default_retrieval=retrieval,
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        llm_temperature=_float_env("LLM_TEMPERATURE", 0.1),
        llm_max_tokens=_int_env("LLM_MAX_TOKENS", 768),
    )
    settings.ensure_directories()
    return settings
