"""Shared pytest fixtures and deterministic offline test doubles."""

import math
from typing import Sequence

import pytest

from src.models import Chunk
from src.storage.bm25_store import tokenize_text


class DeterministicTestEmbedder:
    """
    Lightweight deterministic embedder for fast offline unit/integration tests.
    Projects text tokens into a fixed-dimension L2-normalized vector so Qdrant
    cosine similarity searches behave meaningfully without network downloads.
    """

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.device = "cpu"
        self.model_name = "deterministic-test-embedder"

    @property
    def dimension(self) -> int:
        return self.dim

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize_text(text)
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            bucket = sum(ord(ch) for ch in tok) % self.dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


@pytest.fixture
def fake_embedder() -> DeterministicTestEmbedder:
    return DeterministicTestEmbedder(dim=16)


def make_chunk(
    chunk_id: str,
    text: str,
    doc_id: str = "doc_1",
    filename: str = "sample.txt",
    page_number: int = 1,
    chunk_index: int = 0,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        filename=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        char_count=len(text),
    )
