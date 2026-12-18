"""
Cross-Encoder Reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`).

Educational Notes:
Bi-Encoder (Retrieval) vs Cross-Encoder (Reranking):
- Bi-Encoder (`all-MiniLM-L6-v2`): Encodes query and chunk separately -> fast,
  scales to millions of chunks via Qdrant, but misses fine-grained token-level
  interactions between the query and passage.
- Cross-Encoder (`ms-marco-MiniLM-L-6-v2`): Concatenates `[CLS] query [SEP] chunk [SEP]`
  and passes both through 6 transformer layers simultaneously. Every query token
  attends directly to every passage token, yielding much sharper relevance scores!
- Because a cross-encoder must run a forward pass per `(query, candidate)` pair,
  we apply it ONLY to the top `N` candidates (e.g. 15) produced by RRF. This is
  the classic two-stage Retrieve-and-Rerank architecture.
"""

from typing import Any, Sequence

from sentence_transformers import CrossEncoder

from src.embeddings.embedder import resolve_torch_device
from src.models import SearchResult


class CrossEncoderReranker:
    """Reranks fused retrieval candidates using a joint query-passage Cross-Encoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "auto",
        batch_size: int = 16,
        model_override: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_torch_device(device)
        self.batch_size = batch_size
        self._model: Any = model_override

    @property
    def model(self) -> CrossEncoder:
        """Lazy-load CrossEncoder on first rerank call."""
        if self._model is None:
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """
        Score `(query, candidate.chunk.text)` pairs and return candidates sorted
        by descending cross-encoder relevance logit.
        """
        if not candidates or not query or not query.strip():
            return []

        clean_query = query.strip()
        pairs = [(clean_query, item.chunk.text) for item in candidates]

        raw_scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        # Normalize scalar/0-d/1-d numpy outputs cleanly to list[float]
        if hasattr(raw_scores, "tolist"):
            scores_list = raw_scores.tolist()
        else:
            scores_list = list(raw_scores)
        if not isinstance(scores_list, list):
            scores_list = [scores_list]

        reranked: list[SearchResult] = []
        for item, score in zip(candidates, scores_list):
            score_float = float(score)
            reranked.append(
                SearchResult(
                    chunk=item.chunk,
                    score=score_float,
                    rank=0,  # Assigned after sorting
                    source="reranker",
                    semantic_score=item.semantic_score,
                    semantic_rank=item.semantic_rank,
                    bm25_score=item.bm25_score,
                    bm25_rank=item.bm25_rank,
                    rrf_score=item.rrf_score,
                    rrf_rank=item.rrf_rank,
                    rerank_score=score_float,
                    rerank_rank=0,
                )
            )

        # Sort descending by cross-encoder score, breaking ties via RRF score
        reranked.sort(
            key=lambda r: (
                -(r.rerank_score if r.rerank_score is not None else -1e9),
                -(r.rrf_score if r.rrf_score is not None else -1e9),
                r.chunk.chunk_id,
            )
        )

        if top_k is not None:
            reranked = reranked[:top_k]

        for new_rank, item in enumerate(reranked, start=1):
            item.rank = new_rank
            item.rerank_rank = new_rank

        return reranked
