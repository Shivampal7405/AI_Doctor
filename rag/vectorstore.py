"""Local vector database (Qdrant, runs inside the app). One store per set of passages."""
import hashlib
import logging
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from .documents import DATA

DB_PATH = DATA / "vector_db"
log = logging.getLogger(__name__)


class VectorStore:
    """path=None keeps vectors in memory only, which is what uploaded documents get."""

    def __init__(self, texts: list[str], path: Path | None = None):
        self.texts = texts
        # The name changes with the content, so changed data is never served from old vectors.
        self.name = "p_" + hashlib.sha256("\x00".join(texts).encode()).hexdigest()[:16]
        self._path, self._client = path, None

    def _open(self) -> QdrantClient:
        if self._client is None:
            try:
                self._client = QdrantClient(path=str(self._path)) if self._path else QdrantClient(":memory:")
            except RuntimeError as error:  # another process holds the folder
                log.warning("Vector database is in use, keeping vectors in memory: %s", error)
                self._client = QdrantClient(":memory:")
        return self._client

    def ready(self) -> bool:
        client = self._open()
        return client.collection_exists(self.name) and client.count(self.name).count == len(self.texts)

    def fill(self, vectors: np.ndarray) -> None:
        client = self._open()
        if client.collection_exists(self.name):
            client.delete_collection(self.name)
        client.create_collection(
            self.name, vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)
        )
        client.upload_collection(self.name, vectors=vectors, ids=list(range(len(vectors))))

    def search(self, vector: np.ndarray, allowed: set[int], limit: int = 50) -> list[tuple[int, float]]:
        """(position in texts, cosine score), best first, only among the allowed positions."""
        if not allowed:
            return []
        only = models.Filter(must=[models.HasIdCondition(has_id=sorted(allowed))])
        found = self._open().query_points(self.name, query=vector.tolist(), query_filter=only, limit=limit)
        return [(point.id, point.score) for point in found.points]
