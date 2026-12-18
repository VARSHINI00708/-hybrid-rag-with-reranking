"""
Semantic vector retrieval module.

Combines `DenseEmbedder` (query encoding) and `QdrantStore` (ANN cosine search)
to return ranked dense retrieval results independently of BM25.
"""

from typing import Sequence

from src.embeddings.embedder import DenseEmbedder
from src.models import SearchResult
from src.storage.qdrant_store import QdrantStore


class SemanticRetriever:
    """Executes dense embedding vector search against Qdrant."""

    def __init__(self, embedder: DenseEmbedder, qdrant_store: QdrantStore) -> None:
        self.embedder = embedder
        self.qdrant_store = qdrant_store

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        doc_ids: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        if not query or not query.strip():
            return []
        query_vector = self.embedder.embed_query(query.strip())
        return self.qdrant_store.search(
            query_vector=query_vector,
            top_k=top_k,
            doc_ids=doc_ids,
        )
