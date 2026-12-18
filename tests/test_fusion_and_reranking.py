"""Unit tests for Reciprocal Rank Fusion (RRF) and Cross-Encoder reranking."""

import numpy as np
import pytest

from src.models import SearchResult
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.fusion import reciprocal_rank_fusion
from tests.conftest import make_chunk


class _MockCrossEncoder:
    """Deterministic fake CrossEncoder returning scores based on keyword cues."""

    def predict(self, pairs, batch_size: int = 16, show_progress_bar: bool = False):
        scores = []
        for query, passage in pairs:
            if "exact target answer" in passage.lower():
                scores.append(9.5)
            elif "partial" in passage.lower():
                scores.append(2.1)
            else:
                scores.append(-3.4)
        if len(scores) == 1:
            return np.array(scores[0])
        return np.array(scores)


def test_rrf_combines_ranks_deduplicates_and_preserves_scores() -> None:
    c_both = make_chunk("c_both", "Appears in both semantic and BM25")
    c_sem_only = make_chunk("c_sem_only", "Appears only in semantic")
    c_bm25_only = make_chunk("c_bm25_only", "Appears only in BM25")

    semantic_list = [
        SearchResult(chunk=c_sem_only, score=0.91, rank=1, source="semantic", semantic_score=0.91, semantic_rank=1),
        SearchResult(chunk=c_both, score=0.84, rank=2, source="semantic", semantic_score=0.84, semantic_rank=2),
    ]
    bm25_list = [
        SearchResult(chunk=c_both, score=14.2, rank=1, source="bm25", bm25_score=14.2, bm25_rank=1),
        SearchResult(chunk=c_bm25_only, score=11.0, rank=2, source="bm25", bm25_score=11.0, bm25_rank=2),
    ]

    fused = reciprocal_rank_fusion(
        ranked_lists={"semantic": semantic_list, "bm25": bm25_list},
        rrf_k=60,
    )

    assert len(fused) == 3
    # c_both appears in both lists: 1/(60+2) + 1/(60+1)
    expected_both = (1.0 / 62.0) + (1.0 / 61.0)
    assert fused[0].chunk.chunk_id == "c_both"
    assert fused[0].rrf_score == pytest.approx(expected_both, rel=1e-6)
    assert fused[0].semantic_rank == 2
    assert fused[0].semantic_score == pytest.approx(0.84)
    assert fused[0].bm25_rank == 1
    assert fused[0].bm25_score == pytest.approx(14.2)


def test_cross_encoder_reranks_candidates_and_preserves_prior_metadata() -> None:
    c1 = make_chunk("c1", "Irrelevant noise paragraph")
    c2 = make_chunk("c2", "Partial mention of topic")
    c3 = make_chunk("c3", "This is the exact target answer needed.")

    candidates = [
        SearchResult(chunk=c1, score=0.032, rank=1, source="rrf", rrf_score=0.032, rrf_rank=1),
        SearchResult(chunk=c2, score=0.025, rank=2, source="rrf", rrf_score=0.025, rrf_rank=2),
        SearchResult(chunk=c3, score=0.016, rank=3, source="rrf", rrf_score=0.016, rrf_rank=3),
    ]

    reranker = CrossEncoderReranker(model_override=_MockCrossEncoder())
    reranked = reranker.rerank(query="What is the target answer?", candidates=candidates, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].chunk.chunk_id == "c3"
    assert reranked[0].rank == 1
    assert reranked[0].rerank_rank == 1
    assert reranked[0].rrf_rank == 3
    assert reranked[0].rerank_score == pytest.approx(9.5)
    assert reranked[1].chunk.chunk_id == "c2"


def test_cross_encoder_handles_empty_and_single_candidate() -> None:
    reranker = CrossEncoderReranker(model_override=_MockCrossEncoder())
    assert reranker.rerank("query", []) == []

    single = [SearchResult(chunk=make_chunk("only", "Exact target answer"), score=0.5, rank=1, source="rrf")]
    out = reranker.rerank("query", single, top_k=1)
    assert len(out) == 1
    assert out[0].rerank_score == pytest.approx(9.5)
