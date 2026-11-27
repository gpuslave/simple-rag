from __future__ import annotations

from pathlib import Path

from rag.domain import RetrievedChunk
from rag.ports import EmbeddingError, QueryEmbeddingProvider, RetrievalError

from .qdrant import COLLECTION_NAME, LocalIndexError, chunk_from_payload, open_index

MISSING_INDEX = "local index is missing; run rag sync first"


class QdrantDenseRetriever:
    def __init__(self, state_path: Path, embeddings: QueryEmbeddingProvider) -> None:
        self._path = state_path / "qdrant"
        self._embeddings = embeddings

    def retrieve(self, query: str, *, limit: int) -> tuple[RetrievedChunk, ...]:
        if not self._path.exists():
            raise RetrievalError(MISSING_INDEX)
        try:
            with open_index(self._path) as client:
                if not client.collection_exists(COLLECTION_NAME):
                    raise RetrievalError(MISSING_INDEX)
                points = client.query_points(
                    collection_name=COLLECTION_NAME,
                    query=self._embed(query),
                    using="",
                    limit=limit,
                    with_payload=True,
                    with_vectors=False,
                ).points
                return tuple(
                    RetrievedChunk(
                        chunk=chunk_from_payload(point.payload),
                        score=float(point.score),
                    )
                    for point in points
                )
        except RetrievalError:
            raise
        except LocalIndexError as exc:
            raise RetrievalError(str(exc)) from exc
        except Exception as exc:
            raise RetrievalError("unable to search the local index") from exc

    def _embed(self, query: str) -> list[float]:
        try:
            vector = list(self._embeddings.embed_query(query))
        except EmbeddingError as exc:
            raise RetrievalError(f"unable to embed the question: {exc}") from exc
        if not vector:
            raise RetrievalError("question embedding was empty")
        return vector
