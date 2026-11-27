from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models

from rag.domain import Chunk, IndexedDocumentVersion, SyncStage
from rag.ports import SyncOperationError

COLLECTION_NAME = "chunks"
# Embedded Qdrant allows one client per storage folder and reports a second one
# only through this RuntimeError text.
_BUSY_MARKER = "already accessed by another instance"


class LocalIndexError(RuntimeError):
    """A safe-to-display local index failure."""


@contextmanager
def open_index(path: Path) -> Iterator[QdrantClient]:
    try:
        client = QdrantClient(path=str(path))
    except Exception as exc:
        if _BUSY_MARKER in str(exc):
            raise LocalIndexError(
                "the local index is in use by another rag process"
            ) from exc
        raise LocalIndexError("unable to open the local index") from exc
    try:
        yield client
    finally:
        client.close()


def to_payload(chunk: Chunk) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "chunk_id": chunk.id,
        "document_id": chunk.document_id,
        "source_path": str(chunk.source_path),
        "filename": chunk.filename,
        "content_hash": chunk.content_hash,
        "viewer_page": chunk.viewer_page,
        "page_label": chunk.page_label,
        "chunk_index": chunk.chunk_index,
    }
    return {"text": chunk.text, "metadata": metadata}


def chunk_from_payload(payload: object) -> Chunk:
    if not isinstance(payload, dict):
        raise _invalid_payload()
    metadata = payload.get("metadata")
    text = payload.get("text")
    if not isinstance(metadata, dict) or not isinstance(text, str):
        raise _invalid_payload()
    page_label = metadata.get("page_label")
    if page_label is not None and not isinstance(page_label, str):
        raise _invalid_payload()
    return Chunk(
        id=_string(metadata, "chunk_id"),
        document_id=_string(metadata, "document_id"),
        source_path=Path(_string(metadata, "source_path")),
        filename=_string(metadata, "filename"),
        content_hash=_string(metadata, "content_hash"),
        viewer_page=_integer(metadata, "viewer_page"),
        page_label=page_label,
        chunk_index=_integer(metadata, "chunk_index"),
        text=text,
    )


def _string(metadata: dict[str, Any], key: str) -> str:
    value = metadata.get(key)
    if not isinstance(value, str):
        raise _invalid_payload()
    return value


def _integer(metadata: dict[str, Any], key: str) -> int:
    value = metadata.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise _invalid_payload()
    return value


def _invalid_payload() -> LocalIndexError:
    return LocalIndexError("local index contains invalid chunk metadata")


class QdrantChunkIndex:
    def __init__(self, state_path: Path) -> None:
        self._path = state_path / "qdrant"

    def inventory(self) -> tuple[IndexedDocumentVersion, ...]:
        if not self._path.exists():
            return ()
        grouped: dict[tuple[str, str], list[tuple[str, Chunk]]] = {}
        with self._client("unable to inspect the local Qdrant index") as client:
            if not client.collection_exists(COLLECTION_NAME):
                return ()
            offset: Any = None
            while True:
                records, offset = client.scroll(
                    collection_name=COLLECTION_NAME,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    chunk = chunk_from_payload(record.payload)
                    key = (chunk.document_id, chunk.content_hash)
                    grouped.setdefault(key, []).append((str(record.id), chunk))
                if offset is None:
                    break
        return tuple(
            IndexedDocumentVersion(
                document_id=document_id,
                source_path=points[0][1].source_path,
                filename=points[0][1].filename,
                content_hash=content_hash,
                chunk_ids=tuple(sorted(point_id for point_id, _ in points)),
            )
            for (document_id, content_hash), points in sorted(grouped.items())
        )

    def index(
        self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> None:
        if not chunks:
            return
        dimension = len(vectors[0])
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._client("unable to update the local Qdrant index") as client:
            if client.collection_exists(COLLECTION_NAME):
                self._require_dimension(client, dimension)
            else:
                client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config={
                        "": qdrant_models.VectorParams(
                            size=dimension,
                            distance=qdrant_models.Distance.COSINE,
                        )
                    },
                )
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    qdrant_models.PointStruct(
                        id=chunk.id,
                        vector={"": list(vector)},
                        payload=to_payload(chunk),
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
                wait=True,
            )

    def delete_chunks(self, chunk_ids: Collection[str]) -> None:
        if not chunk_ids or not self._path.exists():
            return
        points: list[qdrant_models.ExtendedPointId] = sorted(chunk_ids)
        with self._client(
            "unable to remove data from the local Qdrant index"
        ) as client:
            if not client.collection_exists(COLLECTION_NAME):
                return
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=qdrant_models.PointIdsList(points=points),
                wait=True,
            )

    @contextmanager
    def _client(self, failure: str) -> Iterator[QdrantClient]:
        try:
            with open_index(self._path) as client:
                yield client
        except SyncOperationError:
            raise
        except LocalIndexError as exc:
            raise SyncOperationError(SyncStage.STORAGE, str(exc)) from exc
        except Exception as exc:
            raise SyncOperationError(SyncStage.STORAGE, failure) from exc

    @staticmethod
    def _require_dimension(client: QdrantClient, dimension: int) -> None:
        vectors = client.get_collection(COLLECTION_NAME).config.params.vectors
        params = vectors.get("") if isinstance(vectors, dict) else vectors
        if params is not None and params.size != dimension:
            raise SyncOperationError(
                SyncStage.STORAGE,
                f"embedding dimension {dimension} differs from index dimension "
                f"{params.size}; rebuild the index",
            )
