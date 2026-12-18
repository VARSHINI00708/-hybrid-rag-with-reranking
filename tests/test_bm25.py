"""Unit tests for persistent BM25 storage and keyword retrieval."""

from pathlib import Path

from src.retrieval.bm25_search import BM25Retriever
from src.storage.bm25_store import BM25Store, tokenize_text
from tests.conftest import make_chunk


def test_tokenize_text_handles_alphanumeric_codes() -> None:
    assert tokenize_text("ERR-BM25-409 with RRF_K=60!") == [
        "err",
        "bm25",
        "409",
        "with",
        "rrf",
        "k",
        "60",
    ]


def test_bm25_persistence_deduplication_and_deletion(tmp_path: Path) -> None:
    index_file = tmp_path / "bm25_index.pkl"
    store = BM25Store(index_path=index_file)

    c1 = make_chunk("d1_p1_c0", "Error ERR-QDRANT-503 happens on port 6333.", doc_id="d1")
    c2 = make_chunk("d2_p1_c0", "Cross-encoder reranker scores query-passage pairs.", doc_id="d2")
    c3 = make_chunk("d3_p1_c0", "BM25 uses IDF and term frequency saturation.", doc_id="d3")

    store.upsert_chunks([c1, c2, c3])
    # Upserting duplicate chunk_id should update in-place, not create 4 entries
    store.upsert_chunks([c1])
    assert store.count() == 3
    assert index_file.exists()

    # Reload from disk to simulate container/process restart
    reloaded = BM25Store(index_path=index_file)
    assert reloaded.count() == 3

    retriever = BM25Retriever(reloaded)
    hits = retriever.retrieve("ERR-QDRANT-503 port 6333", top_k=2)
    assert len(hits) >= 1
    assert hits[0].chunk.chunk_id == "d1_p1_c0"
    assert hits[0].source == "bm25"
    assert hits[0].bm25_rank == 1

    # Filtered retrieval by doc_ids
    filtered = retriever.retrieve("reranker BM25", top_k=5, doc_ids=["d2"])
    assert all(r.chunk.doc_id == "d2" for r in filtered)

    # Deletion persists cleanly
    removed = reloaded.delete_by_doc_id("d1")
    assert removed == 1
    reloaded_again = BM25Store(index_path=index_file)
    assert reloaded_again.count() == 2
    assert all(c.doc_id != "d1" for c in reloaded_again.get_all_chunks())
