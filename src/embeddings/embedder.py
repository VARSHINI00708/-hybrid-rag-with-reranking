"""
Dense embedding wrapper using Sentence-Transformers (bi-encoder architecture).

Educational Notes:
- Bi-Encoders encode queries and document chunks *independently* into fixed-size
  vectors (384 dimensions for `all-MiniLM-L6-v2`).
- Because document vectors are pre-computed at ingestion time and stored in
  Qdrant, querying only needs ONE forward pass for the user's question, making
  semantic retrieval fast (milliseconds) even across thousands of chunks.
- Normalizing embeddings to unit L2 length (`normalize_embeddings=True`) makes
  cosine similarity mathematically identical to inner product.
"""

from typing import Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def resolve_torch_device(preferred: str = "auto") -> str:
    """Choose CUDA GPU if requested/available, otherwise fall back cleanly to CPU."""
    pref = preferred.strip().lower()
    if pref == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class DenseEmbedder:
    """Lazy-loading dense embedding generator backed by SentenceTransformer."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_torch_device(device)
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Load the SentenceTransformer model on first use and cache it in memory."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        """Return the output vector dimensionality (e.g., 384 for all-MiniLM-L6-v2)."""
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError(
                f"Embedding model '{self.model_name}' did not report an embedding dimension."
            )
        return int(dim)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a batch of document chunk texts into L2-normalized dense vectors."""
        if not texts:
            return []
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        if isinstance(vectors, np.ndarray) and vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Encode a single user query into an L2-normalized dense vector."""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty when generating a query embedding.")
        vectors = self.embed_texts([query.strip()])
        return vectors[0]
