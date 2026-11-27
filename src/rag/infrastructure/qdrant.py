from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models

from rag.domain import Chunk, IndexedDocumentVersion, SyncStage
from rag.infrastructure.embeddings import EmbeddingRequestError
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


class LangChainQdrantChunkIndex:
    def __init__(self, state_path: Path, embeddings: Embeddings) -> None:
        self._path = state_path / "qdrant"
        self._embeddings = embeddings

    def inventory(self) -> tuple[IndexedDocumentVersion, ...]:
        if not self._path.exists():
            return ()
        grouped: dict[tuple[str, str], list[Chunk]] = {}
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
                    grouped.setdefault(key, []).append(chunk)
                if offset is None:
                    break
        return tuple(
            IndexedDocumentVersion(
                document_id=document_id,
                source_path=chunks[0].source_path,
                filename=chunks[0].filename,
                content_hash=content_hash,
                chunk_ids=tuple(sorted(chunk.id for chunk in chunks)),
            )
            for (document_id, content_hash), chunks in sorted(grouped.items())
        )

    def contains_all(self, chunk_ids: Sequence[str]) -> bool:
        if not chunk_ids or not self._path.exists():
            return False
        with self._client("unable to inspect the local Qdrant index") as client:
            if not client.collection_exists(COLLECTION_NAME):
                return False
            records = client.retrieve(
                collection_name=COLLECTION_NAME,
                ids=list(chunk_ids),
                with_payload=False,
                with_vectors=False,
            )
            return {str(record.id) for record in records} == set(chunk_ids)

    def index(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        try:
            vectors = self._embeddings.embed_documents([chunk.text for chunk in chunks])
        except EmbeddingRequestError as exc:
            raise SyncOperationError(SyncStage.EMBEDDING, str(exc)) from exc
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._client("unable to update the local Qdrant index") as client:
            if not vectors or any(len(vector) != len(vectors[0]) for vector in vectors):
                raise ValueError("embedding response has inconsistent dimensions")
            if not client.collection_exists(COLLECTION_NAME):
                client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config={
                        "": qdrant_models.VectorParams(
                            size=len(vectors[0]),
                            distance=qdrant_models.Distance.COSINE,
                        )
                    },
                )
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    qdrant_models.PointStruct(
                        id=chunk.id, vector={"": vector}, payload=to_payload(chunk)
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
                wait=True,
            )

    def delete_version(self, document_id: str, content_hash: str) -> None:
        self._delete(
            qdrant_models.Filter(
                must=[
                    self._match("metadata.document_id", document_id),
                    self._match("metadata.content_hash", content_hash),
                ]
            )
        )

    def delete_other_versions(self, document_id: str, keep_hash: str) -> None:
        self._delete(
            qdrant_models.Filter(
                must=[self._match("metadata.document_id", document_id)],
                must_not=[self._match("metadata.content_hash", keep_hash)],
            )
        )

    def delete_document(self, document_id: str) -> None:
        self._delete(
            qdrant_models.Filter(
                must=[self._match("metadata.document_id", document_id)]
            )
        )

    def _delete(self, points_filter: qdrant_models.Filter) -> None:
        if not self._path.exists():
            return
        with self._client(
            "unable to remove data from the local Qdrant index"
        ) as client:
            if not client.collection_exists(COLLECTION_NAME):
                return
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=qdrant_models.FilterSelector(filter=points_filter),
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
    def _match(key: str, value: str) -> qdrant_models.FieldCondition:
        return qdrant_models.FieldCondition(
            key=key,
            match=qdrant_models.MatchValue(value=value),
        )
