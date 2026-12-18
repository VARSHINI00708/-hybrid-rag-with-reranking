"""
End-to-end Hybrid RAG pipeline orchestrator.

Connects document ingestion, chunking, dual-index storage (Qdrant + BM25),
independent retrieval, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking,
and grounded LLM generation.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Sequence

from src.config import RetrievalConfig, Settings, load_settings
from src.embeddings.embedder import DenseEmbedder
from src.generation.llm_client import LLMClient
from src.generation.prompt_builder import PromptBuilder
from src.ingestion.chunker import TextChunker
from src.ingestion.document_loader import DocumentLoader
from src.models import Chunk, DocumentRecord, QueryPipelineResult, SearchResult
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.bm25_search import BM25Retriever
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.semantic_search import SemanticRetriever
from src.storage.bm25_store import BM25Store
from src.storage.doc_registry import DocumentRegistry
from src.storage.qdrant_store import QdrantStore


@dataclass
class IngestResult:
    """Outcome summary returned after attempting to ingest a document."""

    status: str  # "ingested" | "duplicate_skipped"
    record: DocumentRecord
    chunks_created: int
    message: str


class HybridRAGPipeline:
    """Main application facade coordinating indexing, retrieval, reranking, and QA."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: DenseEmbedder | None = None,
        qdrant_store: QdrantStore | None = None,
        bm25_store: BM25Store | None = None,
        reranker: CrossEncoderReranker | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.settings.ensure_directories()

        self.loader = DocumentLoader(
            allowed_extensions=self.settings.allowed_extensions,
            max_file_size_bytes=self.settings.max_file_size_bytes,
        )
        self.chunker = TextChunker(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.embedder = embedder or DenseEmbedder(
            model_name=self.settings.embedding_model,
            device=self.settings.embedding_device,
            batch_size=self.settings.embedding_batch_size,
        )
        self.qdrant_store = qdrant_store or QdrantStore(
            url=self.settings.qdrant_url,
            host=self.settings.qdrant_host,
            port=self.settings.qdrant_port,
            collection_name=self.settings.qdrant_collection,
            timeout=self.settings.qdrant_timeout,
        )
        self.bm25_store = bm25_store or BM25Store(
            index_path=self.settings.bm25_index_path
        )
        self.registry = DocumentRegistry(registry_path=self.settings.doc_registry_path)

        self.semantic_retriever = SemanticRetriever(
            embedder=self.embedder,
            qdrant_store=self.qdrant_store,
        )
        self.bm25_retriever = BM25Retriever(bm25_store=self.bm25_store)
        self.hybrid_retriever = HybridRetriever(
            semantic_retriever=self.semantic_retriever,
            bm25_retriever=self.bm25_retriever,
        )
        self.reranker = reranker or CrossEncoderReranker(
            model_name=self.settings.reranker_model,
            device=self.settings.embedding_device,
        )
        self.llm_client = llm_client or LLMClient(
            settings=self.settings,
            prompt_builder=PromptBuilder(),
        )

    def ingest_file(
        self,
        file_path: Path | str,
        allow_duplicate: bool = False,
    ) -> IngestResult:
        """Ingest a document from a local file path."""
        path = Path(file_path)
        raw_bytes = path.read_bytes()
        return self.ingest_bytes(
            filename=path.name,
            raw_bytes=raw_bytes,
            allow_duplicate=allow_duplicate,
        )

    def ingest_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        allow_duplicate: bool = False,
    ) -> IngestResult:
        """
        Validate, extract, chunk, embed, and persist a document across Qdrant & BM25.

        Uses content-hash deduplication and rolls back partial writes if Qdrant
        fails, keeping Qdrant and BM25 synchronized.
        """
        loaded = self.loader.load_from_bytes(filename=filename, raw_bytes=raw_bytes)

        existing = self.registry.find_by_hash(loaded.file_hash)
        if existing is not None and not allow_duplicate:
            return IngestResult(
                status="duplicate_skipped",
                record=existing,
                chunks_created=0,
                message=(
                    f"Skipped '{loaded.filename}': identical content already indexed "
                    f"as '{existing.filename}' (doc_id={existing.doc_id})."
                ),
            )

        # Persist raw file inside upload_dir using doc_id prefix so rebuilds work offline
        safe_storage_name = f"{loaded.doc_id}_{Path(loaded.filename).name}"
        stored_file_path = self.settings.upload_dir / safe_storage_name
        stored_file_path.write_bytes(raw_bytes)

        chunks: list[Chunk] = self.chunker.chunk_document(loaded)
        if not chunks:
            raise ValueError(f"Chunking produced 0 chunks for '{loaded.filename}'.")

        vectors = self.embedder.embed_texts([c.text for c in chunks])

        # Write Qdrant first; if it fails, remove the uploaded copy cleanly
        try:
            if existing is not None and allow_duplicate:
                self.qdrant_store.delete_by_doc_id(existing.doc_id)
                self.bm25_store.delete_by_doc_id(existing.doc_id)

            self.qdrant_store.upsert_chunks(chunks=chunks, embeddings=vectors)
            self.bm25_store.upsert_chunks(chunks=chunks)
        except Exception:
            # Best-effort rollback to keep both indexes consistent
            try:
                self.qdrant_store.delete_by_doc_id(loaded.doc_id)
            except Exception:
                pass
            self.bm25_store.delete_by_doc_id(loaded.doc_id)
            if stored_file_path.exists() and existing is None:
                stored_file_path.unlink(missing_ok=True)
            raise

        # Store POSIX relative path when inside DATA_DIR for Windows/Linux/Docker portability
        try:
            rel_stored = stored_file_path.relative_to(self.settings.data_dir).as_posix()
        except ValueError:
            rel_stored = str(stored_file_path)

        record = DocumentRecord(
            doc_id=loaded.doc_id,
            filename=loaded.filename,
            file_extension=loaded.file_extension,
            file_hash=loaded.file_hash,
            file_size_bytes=loaded.file_size_bytes,
            page_count=len(loaded.pages),
            chunk_count=len(chunks),
            ingested_at=datetime.now(timezone.utc).isoformat(),
            stored_path=rel_stored,
        )
        self.registry.add_document(record)

        return IngestResult(
            status="ingested",
            record=record,
            chunks_created=len(chunks),
            message=(
                f"Indexed '{record.filename}' ({record.page_count} page(s), "
                f"{record.chunk_count} chunk(s))."
            ),
        )

    def list_documents(self) -> list[DocumentRecord]:
        return self.registry.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from Qdrant, BM25, the registry, and stored uploads."""
        record = self.registry.get_document(doc_id)
        if record is None:
            return False

        self.qdrant_store.delete_by_doc_id(doc_id)
        self.bm25_store.delete_by_doc_id(doc_id)
        self.registry.remove_document(doc_id)

        candidate_path = self._resolve_stored_path(record.stored_path)
        if candidate_path.exists():
            candidate_path.unlink(missing_ok=True)
        return True

    def rebuild_indexes(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict[str, int]:
        """
        Clear and rebuild both Qdrant and BM25 indexes from persisted uploaded files.
        Useful after changing chunk_size / chunk_overlap or recovering from index drift.
        """
        if chunk_size is not None or chunk_overlap is not None:
            new_size = chunk_size if chunk_size is not None else self.chunker.chunk_size
            new_overlap = (
                chunk_overlap if chunk_overlap is not None else self.chunker.chunk_overlap
            )
            self.chunker = TextChunker(chunk_size=new_size, chunk_overlap=new_overlap)

        records = self.registry.list_documents()
        self.qdrant_store.clear_collection()
        self.bm25_store.clear()

        rebuilt_docs = 0
        rebuilt_chunks = 0

        for rec in records:
            file_path = self._resolve_stored_path(rec.stored_path)
            if not file_path.exists():
                self.registry.remove_document(rec.doc_id)
                continue

            loaded = self.loader.load_from_bytes(
                filename=rec.filename,
                raw_bytes=file_path.read_bytes(),
            )
            chunks = self.chunker.chunk_document(loaded)
            if not chunks:
                continue

            vectors = self.embedder.embed_texts([c.text for c in chunks])
            self.qdrant_store.upsert_chunks(chunks=chunks, embeddings=vectors)
            self.bm25_store.upsert_chunks(chunks=chunks)

            updated_rec = DocumentRecord(
                doc_id=rec.doc_id,
                filename=rec.filename,
                file_extension=rec.file_extension,
                file_hash=rec.file_hash,
                file_size_bytes=rec.file_size_bytes,
                page_count=len(loaded.pages),
                chunk_count=len(chunks),
                ingested_at=datetime.now(timezone.utc).isoformat(),
                stored_path=rec.stored_path,
            )
            self.registry.add_document(updated_rec)
            rebuilt_docs += 1
            rebuilt_chunks += len(chunks)

        return {"documents_rebuilt": rebuilt_docs, "chunks_rebuilt": rebuilt_chunks}

    def query(
        self,
        question: str,
        retrieval_config: RetrievalConfig | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> QueryPipelineResult:
        """
        Execute the full Hybrid RAG + Reranking + Grounded Generation pipeline.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        cfg = retrieval_config or self.settings.default_retrieval
        cfg.validate()
        timings: dict[str, float] = {}

        # Stage 1 & 2: Independent Semantic + BM25 Retrieval
        t0 = time.perf_counter()
        semantic_results = self.semantic_retriever.retrieve(
            query=question,
            top_k=cfg.semantic_top_k,
            doc_ids=doc_ids,
        )
        timings["semantic_ms"] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        bm25_results = self.bm25_retriever.retrieve(
            query=question,
            top_k=cfg.bm25_top_k,
            doc_ids=doc_ids,
        )
        timings["bm25_ms"] = (time.perf_counter() - t1) * 1000.0

        # Stage 3: Reciprocal Rank Fusion (RRF)
        t2 = time.perf_counter()
        from src.retrieval.fusion import reciprocal_rank_fusion

        rrf_results = reciprocal_rank_fusion(
            ranked_lists={"semantic": semantic_results, "bm25": bm25_results},
            rrf_k=cfg.rrf_k,
            top_k=None,
        )
        timings["rrf_ms"] = (time.perf_counter() - t2) * 1000.0

        # Stage 4: Cross-Encoder Reranking on top N RRF candidates
        t3 = time.perf_counter()
        reranked_results: list[SearchResult] = []
        if cfg.use_reranker and rrf_results:
            candidates_for_rerank = rrf_results[: cfg.rerank_candidates]
            reranked_results = self.reranker.rerank(
                query=question,
                candidates=candidates_for_rerank,
                top_k=None,
            )
            final_context = reranked_results[: cfg.final_top_k]
        else:
            final_context = rrf_results[: cfg.final_top_k]
        timings["rerank_ms"] = (time.perf_counter() - t3) * 1000.0

        # Stage 5: Grounded LLM Answer Generation
        t4 = time.perf_counter()
        generation = self.llm_client.generate_answer(
            query=question,
            contexts=final_context,
        )
        timings["generation_ms"] = (time.perf_counter() - t4) * 1000.0
        timings["total_ms"] = sum(timings.values())

        return QueryPipelineResult(
            query=question.strip(),
            semantic_results=semantic_results,
            bm25_results=bm25_results,
            rrf_results=rrf_results,
            reranked_results=reranked_results,
            final_context=final_context,
            generation=generation,
            timings_ms=timings,
        )

    def health_status(self) -> dict[str, Any]:
        """Return system health, index consistency, and active LLM provider info."""
        qdrant_ok, qdrant_msg = self.qdrant_store.health_check()
        qdrant_count = self.qdrant_store.count() if qdrant_ok else 0
        bm25_count = self.bm25_store.count()
        provider, model_name, llm_configured = self.llm_client.active_provider_info()
        docs = self.registry.list_documents()
        return {
            "qdrant_ok": qdrant_ok,
            "qdrant_message": qdrant_msg,
            "qdrant_chunks": qdrant_count,
            "bm25_chunks": bm25_count,
            "indexes_in_sync": qdrant_ok and (qdrant_count == bm25_count),
            "document_count": len(docs),
            "llm_provider": provider,
            "llm_model": model_name,
            "llm_configured": llm_configured,
            "embedding_model": self.settings.embedding_model,
            "reranker_model": self.settings.reranker_model,
            "device": self.embedder.device,
        }

    def _resolve_stored_path(self, stored_path: str) -> Path:
        normalized = stored_path.replace("\\", "/")
        path = Path(normalized)
        if not path.is_absolute():
            return (self.settings.data_dir / path).resolve()
        return path
