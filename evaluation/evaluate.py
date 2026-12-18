"""
Reproducible Retrieval & Reranking Evaluation Framework.

Compares four configurations on `evaluation/sample_dataset.json`:
1. Semantic Search alone (Qdrant dense vectors)
2. BM25 alone (rank-bm25 sparse keywords)
3. Hybrid Search with Reciprocal Rank Fusion (RRF)
4. Hybrid Search with RRF + Cross-Encoder Reranking

Metrics computed strictly from actual retrieved chunk IDs (never fabricated):
- Recall@K: Proportion of relevant chunks found within the top K results.
- MRR@K (Mean Reciprocal Rank): Average of 1 / rank of the first relevant hit.
- NDCG@K (Normalized Discounted Cumulative Gain): Rank-aware quality score giving
  higher weight to relevant hits placed near position 1.

Usage:
    python -m evaluation.evaluate --k 3
    python -m evaluation.evaluate --k 3 --in-memory
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Sequence

from src.config import load_settings
from src.embeddings.embedder import DenseEmbedder
from src.models import Chunk, SearchResult
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.bm25_search import BM25Retriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.semantic_search import SemanticRetriever
from src.storage.bm25_store import BM25Store
from src.storage.qdrant_store import QdrantStore

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "sample_dataset.json"


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of ground-truth relevant chunks appearing in the top-K retrieved IDs."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Reciprocal rank (1 / 1-based position) of the first relevant chunk in top-K."""
    if not relevant_ids or k <= 0:
        return 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at cutoff K."""
    if not relevant_ids or k <= 0:
        return 0.0

    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        rel = 1.0 if cid in relevant_ids else 0.0
        if rel > 0.0:
            dcg += rel / math.log2(rank + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


@dataclass
class EvaluationSummary:
    method_name: str
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    num_queries: int


def evaluate_method(
    method_name: str,
    queries: list[dict],
    retrieve_fn: Callable[[str], list[SearchResult]],
    k: int,
) -> EvaluationSummary:
    """Execute `retrieve_fn` over all benchmark queries and average IR metrics."""
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []

    for item in queries:
        relevant = set(item["relevant_chunk_ids"])
        results = retrieve_fn(item["query"])
        retrieved_ids = [r.chunk.chunk_id for r in results]
        recalls.append(recall_at_k(retrieved_ids, relevant, k))
        mrrs.append(mrr_at_k(retrieved_ids, relevant, k))
        ndcgs.append(ndcg_at_k(retrieved_ids, relevant, k))

    n = max(1, len(queries))
    return EvaluationSummary(
        method_name=method_name,
        recall_at_k=sum(recalls) / n,
        mrr_at_k=sum(mrrs) / n,
        ndcg_at_k=sum(ndcgs) / n,
        num_queries=len(queries),
    )


def format_results_table(summaries: list[EvaluationSummary], k: int) -> str:
    """Render an aligned Markdown/console comparison table."""
    lines = [
        f"Evaluation Results (K = {k}, Queries = {summaries[0].num_queries if summaries else 0})",
        "",
        f"| {'Retrieval Strategy':<34} | {f'Recall@{k}':>9} | {f'MRR@{k}':>9} | {f'NDCG@{k}':>9} |",
        f"|{'-' * 36}|{'-' * 11}|{'-' * 11}|{'-' * 11}|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.method_name:<34} | {s.recall_at_k:>9.4f} | {s.mrr_at_k:>9.4f} | {s.ndcg_at_k:>9.4f} |"
        )
    lines.extend(
        [
            "",
            "Metric Definitions:",
            f"- Recall@{k}: Fraction of relevant chunks successfully retrieved in the top {k} positions.",
            f"- MRR@{k}: Mean Reciprocal Rank; rewards placing the first relevant chunk at rank 1 (1.0) vs rank 2 (0.5).",
            f"- NDCG@{k}: Normalized Discounted Cumulative Gain; measures overall ranking quality with logarithmic position discount.",
        ]
    )
    return "\n".join(lines)


def run_detailed_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    k: int = 3,
    candidate_pool: int = 8,
    rrf_k: int = 60,
    in_memory: bool = False,
    embedder: DenseEmbedder | None = None,
    reranker: CrossEncoderReranker | None = None,
) -> tuple[list[EvaluationSummary], list[dict]]:
    """
    Index the sample corpus and benchmark all four retrieval configurations.
    Returns `(summaries, per_query_rows)` for both CLI tables and UI charts.
    """
    settings = load_settings()
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    corpus_items = dataset["corpus"]
    queries = dataset["queries"]

    chunks = [
        Chunk(
            chunk_id=item["chunk_id"],
            doc_id=item["doc_id"],
            filename=item["filename"],
            page_number=int(item["page_number"]),
            chunk_index=idx,
            text=item["text"],
            char_count=len(item["text"]),
        )
        for idx, item in enumerate(corpus_items)
    ]

    active_embedder = embedder or DenseEmbedder(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )
    active_reranker = reranker or CrossEncoderReranker(
        model_name=settings.reranker_model,
        device=settings.embedding_device,
    )

    with TemporaryDirectory() as tmp_dir:
        bm25_store = BM25Store(index_path=Path(tmp_dir) / "eval_bm25.pkl")
        if in_memory:
            qdrant_store = QdrantStore(
                collection_name="hybrid_rag_eval",
                location=":memory:",
            )
        else:
            qdrant_store = QdrantStore(
                url=settings.qdrant_url,
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name="hybrid_rag_eval",
                timeout=settings.qdrant_timeout,
            )

        qdrant_store.clear_collection()
        vectors = active_embedder.embed_texts([c.text for c in chunks])
        qdrant_store.upsert_chunks(chunks=chunks, embeddings=vectors)
        bm25_store.upsert_chunks(chunks=chunks)

        semantic = SemanticRetriever(embedder=active_embedder, qdrant_store=qdrant_store)
        bm25 = BM25Retriever(bm25_store=bm25_store)

        def run_semantic(q: str) -> list[SearchResult]:
            return semantic.retrieve(query=q, top_k=candidate_pool)

        def run_bm25(q: str) -> list[SearchResult]:
            return bm25.retrieve(query=q, top_k=candidate_pool)

        def run_hybrid_rrf(q: str) -> list[SearchResult]:
            return reciprocal_rank_fusion(
                ranked_lists={
                    "semantic": semantic.retrieve(query=q, top_k=candidate_pool),
                    "bm25": bm25.retrieve(query=q, top_k=candidate_pool),
                },
                rrf_k=rrf_k,
                top_k=candidate_pool,
            )

        def run_hybrid_rerank(q: str) -> list[SearchResult]:
            fused = run_hybrid_rrf(q)
            return active_reranker.rerank(query=q, candidates=fused, top_k=k)

        methods = [
            ("1. Semantic Search (Qdrant)", run_semantic),
            ("2. BM25 Keyword Search", run_bm25),
            ("3. Hybrid Search (RRF)", run_hybrid_rrf),
            ("4. Hybrid (RRF) + Cross-Encoder", run_hybrid_rerank),
        ]

        summaries = [
            evaluate_method(name, queries, fn, k) for name, fn in methods
        ]

        per_query_rows: list[dict] = []
        for item in queries:
            relevant = set(item["relevant_chunk_ids"])
            sem_ids = [r.chunk.chunk_id for r in run_semantic(item["query"])]
            bm_ids = [r.chunk.chunk_id for r in run_bm25(item["query"])]
            rrf_ids = [r.chunk.chunk_id for r in run_hybrid_rrf(item["query"])]
            rerank_ids = [r.chunk.chunk_id for r in run_hybrid_rerank(item["query"])]
            per_query_rows.append(
                {
                    "ID": item["query_id"],
                    "Category": item.get("category", "-"),
                    "Query": item["query"],
                    "Target Chunk": ", ".join(sorted(relevant)),
                    "Semantic MRR": round(mrr_at_k(sem_ids, relevant, k), 3),
                    "BM25 MRR": round(mrr_at_k(bm_ids, relevant, k), 3),
                    "RRF MRR": round(mrr_at_k(rrf_ids, relevant, k), 3),
                    "Rerank MRR": round(mrr_at_k(rerank_ids, relevant, k), 3),
                }
            )

        if not in_memory:
            qdrant_store.clear_collection()

    return summaries, per_query_rows


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    k: int = 3,
    candidate_pool: int = 8,
    rrf_k: int = 60,
    in_memory: bool = False,
) -> list[EvaluationSummary]:
    """Index the sample corpus and benchmark all four retrieval configurations."""
    summaries, _ = run_detailed_evaluation(
        dataset_path=dataset_path,
        k=k,
        candidate_pool=candidate_pool,
        rrf_k=rrf_k,
        in_memory=in_memory,
    )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hybrid RAG retrieval strategies.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--k", type=int, default=3, help="Cutoff K for Recall@K, MRR@K, NDCG@K")
    parser.add_argument(
        "--candidates",
        type=int,
        default=8,
        help="Candidate pool size per retriever before fusion/reranking",
    )
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF smoothing constant")
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Run evaluation against Qdrant :memory: mode instead of Docker Qdrant server.",
    )
    args = parser.parse_args()

    summaries = run_evaluation(
        dataset_path=args.dataset,
        k=args.k,
        candidate_pool=args.candidates,
        rrf_k=args.rrf_k,
        in_memory=args.in_memory,
    )
    print(format_results_table(summaries, k=args.k))


if __name__ == "__main__":
    main()
