"""
Hybrid retrieval orchestrator combining semantic search, BM25, and RRF fusion.
"""

from dataclasses import dataclass
from typing import Sequence

from src.models import SearchResult
from src.retrieval.bm25_search import BM25Retriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.semantic_search import SemanticRetriever


@dataclass
class HybridRetrievalOutput:
    """Intermediate and fused outputs for observability in UI and evaluation."""

    semantic_results: list[SearchResult]
    bm25_results: list[SearchResult]
    rrf_results: list[SearchResult]


class HybridRetriever:
    """Runs semantic and BM25 retrieval independently and fuses via RRF."""

    def __init__(
        self,
        semantic_retriever: SemanticRetriever,
        bm25_retriever: BM25Retriever,
    ) -> None:
        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever

    def retrieve(
        self,
        query: str,
        semantic_top_k: int = 10,
        bm25_top_k: int = 10,
        rrf_k: int = 60,
        fusion_top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> HybridRetrievalOutput:
        semantic_results = self.semantic_retriever.retrieve(
            query=query,
            top_k=semantic_top_k,
            doc_ids=doc_ids,
        )
        bm25_results = self.bm25_retriever.retrieve(
            query=query,
            top_k=bm25_top_k,
            doc_ids=doc_ids,
        )
        rrf_results = reciprocal_rank_fusion(
            ranked_lists={
                "semantic": semantic_results,
                "bm25": bm25_results,
            },
            rrf_k=rrf_k,
            top_k=fusion_top_k,
        )
        return HybridRetrievalOutput(
            semantic_results=semantic_results,
            bm25_results=bm25_results,
            rrf_results=rrf_results,
        )
