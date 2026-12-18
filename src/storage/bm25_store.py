"""
Persistent BM25 (Best Matching 25) keyword index store.

Educational Notes:
- BM25 is a probabilistic sparse retrieval algorithm that improves on TF-IDF by:
  1. Applying term-frequency saturation (seeing a word 20 times isn't 20x better
     than seeing it 3 times).
  2. Normalizing by document length relative to average corpus length (`b` param).
  3. Weighting rare terms higher via Inverse Document Frequency (IDF).
- Why pair BM25 with semantic search?
  Dense embeddings capture meaning/synonyms ("car" <-> "automobile"), whereas
  BM25 excels at exact identifiers, acronyms, error codes, formulas, and proper
  nouns ("RRF_K=60", "ms-marco-MiniLM-L-6-v2", "HNSW").
"""

import os
import pickle
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence

from rank_bm25 import BM25Okapi

from src.models import Chunk, SearchResult

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize_text(text: str) -> list[str]:
    """
    Lowercase alphanumeric tokenizer shared between indexing and querying.
    Using the exact same tokenizer at index time and query time is essential
    for consistent BM25 term matching.
    """
    if not text:
        return []
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Store:
    """Manages a locally persisted BM25Okapi index synchronized with Qdrant chunks."""

    def __init__(self, index_path: Path | str) -> None:
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._chunks: list[Chunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def _rebuild_index(self) -> None:
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        try:
            with self.index_path.open("rb") as f:
                data = pickle.load(f)
            raw_chunks = data.get("chunks", [])
            self._chunks = [
                c if isinstance(c, Chunk) else Chunk.from_payload(c) for c in raw_chunks
            ]
            self._tokenized_corpus = data.get(
                "tokenized_corpus", [tokenize_text(c.text) for c in self._chunks]
            )
            self._rebuild_index()
        except Exception:
            # Start empty if persisted index file is unreadable/corrupted
            self._chunks = []
            self._tokenized_corpus = []
            self._bm25 = None

    def _save(self) -> None:
        """Persist chunks and tokenized corpus atomically."""
        payload = {
            "chunks": [c.to_payload() for c in self._chunks],
            "tokenized_corpus": self._tokenized_corpus,
        }
        with NamedTemporaryFile(
            mode="wb",
            dir=str(self.index_path.parent),
            delete=False,
            suffix=".tmp",
        ) as tmp:
            pickle.dump(payload, tmp, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, self.index_path)

    def upsert_chunks(self, chunks: Sequence[Chunk]) -> int:
        """Add or update chunks in the BM25 index without creating duplicates."""
        if not chunks:
            return 0

        existing_by_id: dict[str, int] = {
            c.chunk_id: idx for idx, c in enumerate(self._chunks)
        }
        added_or_updated = 0

        for chunk in chunks:
            tokens = tokenize_text(chunk.text)
            if chunk.chunk_id in existing_by_id:
                idx = existing_by_id[chunk.chunk_id]
                self._chunks[idx] = chunk
                self._tokenized_corpus[idx] = tokens
            else:
                existing_by_id[chunk.chunk_id] = len(self._chunks)
                self._chunks.append(chunk)
                self._tokenized_corpus.append(tokens)
            added_or_updated += 1

        self._rebuild_index()
        self._save()
        return added_or_updated

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_ids: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        """Rank indexed chunks by BM25 score for the given query string."""
        if not self._chunks or self._bm25 is None:
            return []

        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        allowed_docs = set(doc_ids) if doc_ids else None
        query_token_set = set(query_tokens)

        scored_candidates: list[tuple[int, float]] = []
        for idx, raw_score in enumerate(scores):
            chunk = self._chunks[idx]
            if allowed_docs is not None and chunk.doc_id not in allowed_docs:
                continue

            chunk_tokens = set(self._tokenized_corpus[idx])
            has_overlap = bool(query_token_set & chunk_tokens)
            if not has_overlap:
                continue

            # Edge-case guard: in tiny 1-2 chunk corpora, rank_bm25's IDF can clamp
            # near 0.0 even when terms match. Keep positive matches with tiny epsilon
            # tie-breaker based on term overlap ratio.
            score_val = float(raw_score)
            if score_val <= 0.0:
                overlap_ratio = len(query_token_set & chunk_tokens) / len(query_token_set)
                score_val = 1e-6 * overlap_ratio

            scored_candidates.append((idx, score_val))

        scored_candidates.sort(key=lambda item: item[1], reverse=True)
        top_candidates = scored_candidates[:top_k]

        results: list[SearchResult] = []
        for rank, (idx, score_val) in enumerate(top_candidates, start=1):
            results.append(
                SearchResult(
                    chunk=self._chunks[idx],
                    score=score_val,
                    rank=rank,
                    source="bm25",
                    bm25_score=score_val,
                    bm25_rank=rank,
                )
            )
        return results

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Remove all chunks belonging to `doc_id` and rebuild the BM25 index."""
        before = len(self._chunks)
        kept = [
            (chunk, tokens)
            for chunk, tokens in zip(self._chunks, self._tokenized_corpus)
            if chunk.doc_id != doc_id
        ]
        if len(kept) == before:
            return 0

        self._chunks = [item[0] for item in kept]
        self._tokenized_corpus = [item[1] for item in kept]
        self._rebuild_index()
        self._save()
        return before - len(kept)

    def clear(self) -> None:
        """Clear all BM25 data from memory and disk."""
        self._chunks = []
        self._tokenized_corpus = []
        self._bm25 = None
        self._save()

    def count(self) -> int:
        return len(self._chunks)

    def get_all_chunks(self) -> list[Chunk]:
        return list(self._chunks)
