"""
Qdrant vector database integration using the modern `query_points` API.

Educational Notes:
- Qdrant stores high-dimensional dense vectors alongside rich JSON payloads
  (filename, page_number, chunk_id, doc_id, text).
- Qdrant uses HNSW (Hierarchical Navigable Small World) graphs internally to
  perform Approximate Nearest Neighbor (ANN) search in sub-linear time.
- Because Qdrant requires point IDs to be either unsigned 64-bit integers or UUIDs,
  we deterministically map our human-readable `chunk_id` (e.g. `doc_abc_p1_c0`)
  to a UUIDv5 while storing the canonical `chunk_id` inside the payload. That
  way upserts are idempotent and IDs stay 100% consistent with the BM25 index.
"""

import uuid
from typing import Sequence

from qdrant_client import QdrantClient, models

from src.models import Chunk, SearchResult


class QdrantStoreError(RuntimeError):
    """Raised when Qdrant is unreachable or returns a storage/query error."""


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Deterministically convert a canonical chunk_id string into a valid UUIDv5."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class QdrantStore:
    """Manages Qdrant collection lifecycle, chunk upserts, filtering, and vector search."""

    def __init__(
        self,
        url: str | None = None,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "hybrid_rag_chunks",
        timeout: int = 30,
        location: str | None = None,
    ) -> None:
        self.url = url.strip() if url else None
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.timeout = timeout
        self.location = location
        self._client: QdrantClient | None = None

    @property
    def client(self) -> QdrantClient:
        """Lazily initialize QdrantClient (QDRANT_URL, host/port, or test :memory:)."""
        if self._client is None:
            if self.location:
                self._client = QdrantClient(location=self.location)
            elif self.url:
                self._client = QdrantClient(url=self.url, timeout=self.timeout)
            else:
                self._client = QdrantClient(
                    host=self.host,
                    port=self.port,
                    timeout=self.timeout,
                )
        return self._client

    def health_check(self) -> tuple[bool, str]:
        """Verify Qdrant connectivity and return (is_healthy, diagnostic_message)."""
        target = self.location or self.url or f"http://{self.host}:{self.port}"
        try:
            self.client.get_collections()
            return True, f"Connected to Qdrant ({target})"
        except Exception as exc:
            return False, (
                f"Cannot connect to Qdrant at {target}. "
                f"Ensure Qdrant is running via Docker Compose (`docker compose up -d qdrant`). "
                f"Details: {exc}"
            )

    def ensure_collection(self, vector_size: int) -> None:
        """Create the Qdrant collection with COSINE distance if it does not exist."""
        try:
            exists = self.client.collection_exists(collection_name=self.collection_name)
            if not exists:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
                # Index `doc_id` for fast filtered deletion and document-scoped search
                if not self.location:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name="doc_id",
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
        except Exception as exc:
            raise QdrantStoreError(
                f"Failed to initialize Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        batch_size: int = 100,
    ) -> int:
        """Store chunk vectors and payloads in Qdrant using idempotent deterministic IDs."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        vector_size = len(embeddings[0])
        self.ensure_collection(vector_size=vector_size)

        points = [
            models.PointStruct(
                id=chunk_id_to_uuid(chunk.chunk_id),
                vector=list(vec),
                payload=chunk.to_payload(),
            )
            for chunk, vec in zip(chunks, embeddings)
        ]

        try:
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch,
                    wait=True,
                )
            return len(points)
        except Exception as exc:
            raise QdrantStoreError(f"Failed to upsert chunks into Qdrant: {exc}") from exc

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        doc_ids: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        """Run dense vector similarity search via Qdrant's `query_points` API."""
        try:
            if not self.client.collection_exists(collection_name=self.collection_name):
                return []

            query_filter = None
            if doc_ids:
                query_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchAny(any=list(doc_ids)),
                        )
                    ]
                )

            response = self.client.query_points(
                collection_name=self.collection_name,
                query=list(query_vector),
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )

            results: list[SearchResult] = []
            for rank, point in enumerate(response.points, start=1):
                payload = point.payload or {}
                chunk = Chunk.from_payload(payload)
                score = float(point.score)
                results.append(
                    SearchResult(
                        chunk=chunk,
                        score=score,
                        rank=rank,
                        source="semantic",
                        semantic_score=score,
                        semantic_rank=rank,
                    )
                )
            return results
        except Exception as exc:
            raise QdrantStoreError(f"Qdrant semantic search failed: {exc}") from exc

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all vectors belonging to a specific document ID."""
        try:
            if not self.client.collection_exists(collection_name=self.collection_name):
                return
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as exc:
            raise QdrantStoreError(
                f"Failed to delete document '{doc_id}' from Qdrant: {exc}"
            ) from exc

    def clear_collection(self) -> None:
        """Delete the entire Qdrant collection so it can be cleanly rebuilt."""
        try:
            if self.client.collection_exists(collection_name=self.collection_name):
                self.client.delete_collection(collection_name=self.collection_name)
        except Exception as exc:
            raise QdrantStoreError(
                f"Failed to clear Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    def count(self) -> int:
        """Return the number of indexed chunk vectors currently stored in Qdrant."""
        try:
            if not self.client.collection_exists(collection_name=self.collection_name):
                return 0
            info = self.client.count(collection_name=self.collection_name, exact=True)
            return int(info.count)
        except Exception:
            return 0
