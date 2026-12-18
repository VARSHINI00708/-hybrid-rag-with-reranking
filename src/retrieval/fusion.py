"""
Reciprocal Rank Fusion (RRF) for combining heterogeneous retrieval rankings.

Educational Notes:
Why can't we simply add `semantic_score + bm25_score`?
- Cosine similarity from Qdrant sits in roughly [-1, 1] (typically 0.2 to 0.85).
- BM25 scores are unbounded positive floats (e.g., 1.4 to 28.7) that vary wildly
  with query length and corpus statistics.
Adding raw scores would let BM25 dominate blindly.

How RRF solves this (Cormack et al., 2009):
RRF ignores raw score magnitudes and uses only *rank positions*:
    RRF_score(d) = sum over retrievers r of: 1 / (k + rank_r(d))
where `k` (default 60) dampens the advantage of rank 1 over rank 2/3, rewarding
chunks that appear consistently near the top in BOTH semantic and BM25 lists.
"""

from dataclasses import dataclass

from src.models import Chunk, SearchResult


@dataclass
class _FusionAccumulator:
    chunk: Chunk
    rrf_score: float = 0.0
    semantic_score: float | None = None
    semantic_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[SearchResult]],
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[SearchResult]:
    """
    Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Args:
        ranked_lists: Mapping of retriever name (e.g. "semantic", "bm25") to
            ordered SearchResult lists (1-based ranks).
        rrf_k: Smoothing constant k >= 1 (default 60). Smaller k favors top-1 hits;
            larger k blends deeper ranks more evenly.
        top_k: Optional limit on the number of fused results returned.

    Returns:
        Deduplicated list of SearchResult objects sorted by descending RRF score,
        with original semantic/BM25 scores and ranks preserved.
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1.")

    accumulators: dict[str, _FusionAccumulator] = {}

    for method_name, results in ranked_lists.items():
        # Defensive deduplication within a single retriever list so the same chunk
        # cannot contribute twice from the same retriever.
        seen_in_list: set[str] = set()
        for position, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)

            rank = item.rank if item.rank >= 1 else position
            contribution = 1.0 / (rrf_k + rank)

            if cid not in accumulators:
                accumulators[cid] = _FusionAccumulator(chunk=item.chunk)

            acc = accumulators[cid]
            acc.rrf_score += contribution

            if method_name == "semantic" or item.semantic_score is not None:
                if acc.semantic_score is None:
                    acc.semantic_score = (
                        item.semantic_score if item.semantic_score is not None else item.score
                    )
                    acc.semantic_rank = (
                        item.semantic_rank if item.semantic_rank is not None else rank
                    )

            if method_name == "bm25" or item.bm25_score is not None:
                if acc.bm25_score is None:
                    acc.bm25_score = (
                        item.bm25_score if item.bm25_score is not None else item.score
                    )
                    acc.bm25_rank = (
                        item.bm25_rank if item.bm25_rank is not None else rank
                    )

    # Sort deterministically by RRF score (desc), then best underlying scores, then chunk_id
    sorted_accs = sorted(
        accumulators.values(),
        key=lambda a: (
            -a.rrf_score,
            -(a.semantic_score if a.semantic_score is not None else -1e9),
            -(a.bm25_score if a.bm25_score is not None else -1e9),
            a.chunk.chunk_id,
        ),
    )

    if top_k is not None:
        sorted_accs = sorted_accs[:top_k]

    fused_results: list[SearchResult] = []
    for rank, acc in enumerate(sorted_accs, start=1):
        fused_results.append(
            SearchResult(
                chunk=acc.chunk,
                score=acc.rrf_score,
                rank=rank,
                source="rrf",
                semantic_score=acc.semantic_score,
                semantic_rank=acc.semantic_rank,
                bm25_score=acc.bm25_score,
                bm25_rank=acc.bm25_rank,
                rrf_score=acc.rrf_score,
                rrf_rank=rank,
            )
        )

    return fused_results
