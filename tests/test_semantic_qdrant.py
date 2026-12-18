"""Unit tests for Qdrant vector store and semantic retrieval."""

import pytest

from src.retrieval.semantic_search import SemanticRetriever
from src.storage.qdrant_store import QdrantStore, QdrantStoreError, chunk_id_to_uuid
from tests.conftest import DeterministicTestEmbedder, make_chunk


def test_chunk_id_uuid_mapping_is_deterministic() -> None:
    u1 = chunk_id_to_uuid("doc_abc_p1_c0")
    u2 = chunk_id_to_uuid("doc_abc_p1_c0")
    u3 = chunk_id_to_uuid("doc_abc_p1_c1")
    assert u1 == u2
    assert u1 != u3


def test_qdrant_in_memory_upsert_search_filter_and_delete(
    fake_embedder: DeterministicTestEmbedder,
) -> None:
    store = QdrantStore(collection_name="test_collection", location=":memory:")
    chunks = [
        make_chunk("docA_p1_c0", "HNSW graph search in Qdrant vector database.", doc_id="docA"),
        make_chunk("docB_p1_c0", "Chocolate cake baking recipe with vanilla.", doc_id="docB"),
    ]
    vectors = fake_embedder.embed_texts([c.text for c in chunks])
    upserted = store.upsert_chunks(chunks, vectors)
    assert upserted == 2
    assert store.count() == 2

    retriever = SemanticRetriever(embedder=fake_embedder, qdrant_store=store)
    results = retriever.retrieve("Qdrant vector database HNSW", top_k=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "docA_p1_c0"
    assert results[0].source == "semantic"
    assert results[0].semantic_rank == 1
    assert results[0].semantic_score is not None

    # Filtered search restricts to docB
    filtered = retriever.retrieve("Qdrant vector database", top_k=5, doc_ids=["docB"])
    assert len(filtered) == 1
    assert filtered[0].chunk.doc_id == "docB"

    # Delete docA
    store.delete_by_doc_id("docA")
    assert store.count() == 1

    # Clear entire collection
    store.clear_collection()
    assert store.count() == 0


def test_qdrant_reports_connection_error_without_silent_fallback() -> None:
    # Point to an unused localhost port so connection fails deterministically
    store = QdrantStore(host="127.0.0.1", port=59999, timeout=1)
    healthy, msg = store.health_check()
    assert healthy is False
    assert "Cannot connect to Qdrant" in msg

    with pytest.raises(QdrantStoreError):
        store.ensure_collection(vector_size=16)
