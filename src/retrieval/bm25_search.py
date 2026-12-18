"""
BM25 keyword retrieval module.

Kept separate from `BM25Store` so the retrieval interface stays symmetric with
`SemanticRetriever` and can be tested, swapped, or benchmarked independently.
"""

from typing import Sequence

from src.models import SearchResult
from src.storage.bm25_store import BM25Store


class BM25Retriever:
    """Executes sparse keyword retrieval over the persisted BM25 index."""

    def __init__(self, bm25_store: BM25Store) -> None:
        self.bm25_store = bm25_store

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        doc_ids: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        if not query or not query.strip():
            return []
        return self.bm25_store.search(query=query.strip(), top_k=top_k, doc_ids=doc_ids)
