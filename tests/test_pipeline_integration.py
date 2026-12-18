"""End-to-end integration tests for HybridRAGPipeline and evaluation metrics."""

import math
from pathlib import Path

import pytest

from evaluation.evaluate import mrr_at_k, ndcg_at_k, recall_at_k
from src.config import RetrievalConfig, Settings
from src.pipeline import HybridRAGPipeline
from src.reranking.reranker import CrossEncoderReranker
from src.storage.qdrant_store import QdrantStore
from tests.conftest import DeterministicTestEmbedder


class _RelevanceMockCrossEncoder:
    """Scores query-passage overlap cleanly for deterministic integration tests."""

    def predict(self, pairs, batch_size: int = 16, show_progress_bar: bool = False):
        scores = []
        for query, text in pairs:
            q_words = set(query.lower().split())
            t_words = set(text.lower().split())
            scores.append(float(len(q_words & t_words)))
        return scores


def _make_test_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        upload_dir=data_dir / "uploads",
        bm25_index_path=data_dir / "indexes" / "bm25_index.pkl",
        doc_registry_path=data_dir / "indexes" / "documents.json",
        max_file_size_mb=10,
        chunk_size=140,
        chunk_overlap=30,
        llm_provider="none",
    )


def test_full_pipeline_ingest_query_delete_and_rebuild(
    tmp_path: Path,
    fake_embedder: DeterministicTestEmbedder,
) -> None:
    settings = _make_test_settings(tmp_path)
    qdrant_store = QdrantStore(collection_name="test_rag", location=":memory:")
    reranker = CrossEncoderReranker(model_override=_RelevanceMockCrossEncoder())

    pipeline = HybridRAGPipeline(
        settings=settings,
        embedder=fake_embedder,
        qdrant_store=qdrant_store,
        reranker=reranker,
    )

    doc1_bytes = (
        b"Reciprocal Rank Fusion combines Qdrant semantic vectors and BM25 rankings using k=60."
    )
    doc2_bytes = (
        b"PostgreSQL uses B-Tree indexes for relational queries in transaction systems."
    )

    res1 = pipeline.ingest_bytes("rrf_notes.txt", doc1_bytes)
    assert res1.status == "ingested"
    assert res1.chunks_created == 1

    # Duplicate content should be skipped cleanly
    dup_res = pipeline.ingest_bytes("rrf_notes_copy.txt", doc1_bytes)
    assert dup_res.status == "duplicate_skipped"

    res2 = pipeline.ingest_bytes("postgres_notes.txt", doc2_bytes)
    assert res2.status == "ingested"

    health = pipeline.health_status()
    assert health["document_count"] == 2
    assert health["qdrant_chunks"] == health["bm25_chunks"] == 2
    assert health["indexes_in_sync"] is True

    # Query end-to-end
    cfg = RetrievalConfig(
        semantic_top_k=5,
        bm25_top_k=5,
        rrf_k=60,
        rerank_candidates=5,
        final_top_k=2,
        use_reranker=True,
    )
    out = pipeline.query("How does Reciprocal Rank Fusion combine Qdrant and BM25?", retrieval_config=cfg)
    assert len(out.semantic_results) >= 1
    assert len(out.bm25_results) >= 1
    assert len(out.rrf_results) >= 1
    assert len(out.reranked_results) >= 1
    assert out.final_context[0].chunk.filename == "rrf_notes.txt"
    assert out.generation.is_fallback is True
    assert "Development Fallback" in out.generation.answer
    assert len(out.generation.citations) >= 1

    # Delete doc2 and verify sync
    assert pipeline.delete_document(res2.record.doc_id) is True
    assert pipeline.qdrant_store.count() == 1
    assert pipeline.bm25_store.count() == 1

    # Rebuild indexes with smaller chunk size
    summary = pipeline.rebuild_indexes(chunk_size=60, chunk_overlap=10)
    assert summary["documents_rebuilt"] == 1
    assert summary["chunks_rebuilt"] >= 2
    assert pipeline.qdrant_store.count() == pipeline.bm25_store.count()


def test_pipeline_returns_not_found_when_no_chunks_exist(
    tmp_path: Path,
    fake_embedder: DeterministicTestEmbedder,
) -> None:
    settings = _make_test_settings(tmp_path)
    pipeline = HybridRAGPipeline(
        settings=settings,
        embedder=fake_embedder,
        qdrant_store=QdrantStore(collection_name="empty_rag", location=":memory:"),
        reranker=CrossEncoderReranker(model_override=_RelevanceMockCrossEncoder()),
    )
    out = pipeline.query("What is the capital of Mars?")
    assert out.generation.supported_by_context is False
    assert "not found" in out.generation.answer.lower()
    assert out.generation.citations == []


def test_evaluation_metrics_calculations() -> None:
    relevant = {"c2", "c4"}
    retrieved = ["c1", "c2", "c3", "c4"]

    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)
    assert mrr_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)  # first hit at rank 2

    # DCG@3: only rank 2 hits -> 1/log2(3)
    # IDCG@3: 2 relevant docs -> 1/log2(2) + 1/log2(3)
    expected_ndcg = (1.0 / math.log2(3)) / ((1.0 / math.log2(2)) + (1.0 / math.log2(3)))
    assert ndcg_at_k(retrieved, relevant, k=3) == pytest.approx(expected_ndcg)
