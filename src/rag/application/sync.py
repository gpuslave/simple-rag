from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from rag.domain import (
    Chunk,
    Document,
    IndexedDocumentVersion,
    Page,
    SkippedPage,
    SyncAction,
    SyncChange,
    SyncFailure,
    SyncOutcome,
    SyncReport,
    SyncStage,
)
from rag.ports import (
    ChunkIndex,
    CorpusSource,
    CorpusSourceError,
    EmbeddingError,
    EmbeddingProvider,
    PageChunker,
    PdfExtractor,
    SyncOperationError,
)


class SyncExecutionError(RuntimeError):
    """A safe-to-display synchronization failure."""


@dataclass(frozen=True)
class _DocumentResult:
    change: SyncChange
    indexed_pages: int = 0
    indexed_chunks: int = 0
    skipped_pages: tuple[SkippedPage, ...] = ()
    warnings: tuple[str, ...] = ()
    failure: SyncFailure | None = None


class SyncCorpus:
    def __init__(
        self,
        source: CorpusSource,
        extractor: PdfExtractor,
        chunker: PageChunker,
        embeddings: EmbeddingProvider,
        index: ChunkIndex,
    ) -> None:
        self._source = source
        self._extractor = extractor
        self._chunker = chunker
        self._embeddings = embeddings
        self._index = index

    def synchronize(
        self, *, dry_run: bool = False, allow_empty_corpus: bool = False
    ) -> SyncReport:
        try:
            documents = tuple(self._source.discover())
            inventory = tuple(self._index.inventory())
        except (CorpusSourceError, SyncOperationError) as exc:
            raise SyncExecutionError(str(exc)) from exc

        versions_by_document: dict[str, list[IndexedDocumentVersion]] = defaultdict(
            list
        )
        for version in inventory:
            versions_by_document[version.document_id].append(version)
        if not documents and versions_by_document and not allow_empty_corpus:
            count = len(versions_by_document)
            raise SyncExecutionError(
                f"the corpus has no PDFs but the index holds {count} "
                f"document{'' if count == 1 else 's'}; "
                "pass --allow-empty-corpus to remove them"
            )

        results = [
            self._sync_document(
                document, versions_by_document.get(document.id, []), dry_run=dry_run
            )
            for document in documents
        ]
        deferred = any(result.failure is not None for result in results)
        present_ids = {document.id for document in documents}
        missing = sorted(
            (
                versions
                for document_id, versions in versions_by_document.items()
                if document_id not in present_ids
            ),
            key=lambda versions: str(versions[0].source_path),
        )
        results.extend(
            self._remove_document(versions, dry_run=dry_run, deferred=deferred)
            for versions in missing
        )

        return SyncReport(
            dry_run=dry_run,
            indexed_documents=sum(1 for result in results if result.indexed_chunks > 0),
            unchanged_documents=sum(
                1 for result in results if result.change.outcome is SyncOutcome.SKIPPED
            ),
            indexed_pages=sum(result.indexed_pages for result in results),
            indexed_chunks=sum(result.indexed_chunks for result in results),
            skipped_pages=tuple(
                page for result in results for page in result.skipped_pages
            ),
            changes=tuple(result.change for result in results),
            warnings=tuple(
                warning for result in results for warning in result.warnings
            ),
            failures=tuple(
                result.failure for result in results if result.failure is not None
            ),
        )

    def _sync_document(
        self,
        document: Document,
        versions: Sequence[IndexedDocumentVersion],
        *,
        dry_run: bool,
    ) -> _DocumentResult:
        # Chunk ids derive from the content hash, the page and the chunk text, so
        # comparing id sets catches content changes, [chunking] changes and the
        # leftovers of an interrupted run alike.
        existing = {chunk_id for version in versions for chunk_id in version.chunk_ids}
        action = SyncAction.UPDATE if versions else SyncAction.ADD
        previous_hash = self._previous_hash(versions, document.content_hash)
        skipped_pages: tuple[SkippedPage, ...] = ()
        warnings: list[str] = []
        try:
            pages = tuple(self._extractor.extract(document))
            usable_pages, skipped_pages = self._split_textless(document, pages)
            warnings.extend(
                f"textless page skipped: {document.filename}, PDF p. {page.viewer_page}"
                for page in skipped_pages
            )
            chunks = tuple(self._chunker.split(document, usable_pages))
            if not chunks:
                # A scan without a text layer stays textless on every retry, so it
                # is a warning: its old chunks go and removals elsewhere proceed.
                warnings.append(
                    f"no indexable text found in {document.filename}; "
                    "the document is not indexed"
                )

            current = {chunk.id for chunk in chunks}
            if current == existing:
                return _DocumentResult(
                    change=self._change(
                        document, SyncAction.SKIP, SyncOutcome.SKIPPED, previous_hash
                    ),
                    skipped_pages=skipped_pages,
                    warnings=tuple(warnings),
                )
            if dry_run:
                return _DocumentResult(
                    change=self._change(
                        document, action, SyncOutcome.PLANNED, previous_hash
                    ),
                    skipped_pages=skipped_pages,
                    warnings=tuple(warnings),
                )

            new_chunks = tuple(chunk for chunk in chunks if chunk.id not in existing)
            if new_chunks:
                vectors = self._embed(new_chunks)
                try:
                    self._index.index(new_chunks, vectors)
                except SyncOperationError:
                    warnings.extend(self._discard(document, new_chunks))
                    raise
            self._index.delete_chunks(existing - current)
        except SyncOperationError as exc:
            return _DocumentResult(
                change=self._change(
                    document, action, SyncOutcome.FAILED, previous_hash
                ),
                skipped_pages=skipped_pages,
                warnings=tuple(warnings),
                failure=SyncFailure(
                    source_path=document.source_path,
                    stage=exc.stage,
                    message=str(exc),
                ),
            )

        return _DocumentResult(
            change=self._change(document, action, SyncOutcome.COMPLETED, previous_hash),
            indexed_pages=len(usable_pages),
            indexed_chunks=len(chunks),
            skipped_pages=skipped_pages,
            warnings=tuple(warnings),
        )

    def _remove_document(
        self,
        versions: Sequence[IndexedDocumentVersion],
        *,
        dry_run: bool,
        deferred: bool,
    ) -> _DocumentResult:
        first = versions[0]
        if deferred:
            return _DocumentResult(self._removal_change(first, SyncOutcome.DEFERRED))
        if dry_run:
            return _DocumentResult(self._removal_change(first, SyncOutcome.PLANNED))
        try:
            self._index.delete_chunks(
                {chunk_id for version in versions for chunk_id in version.chunk_ids}
            )
        except SyncOperationError as exc:
            return _DocumentResult(
                change=self._removal_change(first, SyncOutcome.FAILED),
                failure=SyncFailure(
                    source_path=first.source_path,
                    stage=exc.stage,
                    message=str(exc),
                ),
            )
        return _DocumentResult(self._removal_change(first, SyncOutcome.COMPLETED))

    def _embed(self, chunks: Sequence[Chunk]) -> Sequence[Sequence[float]]:
        try:
            vectors = self._embeddings.embed_documents([chunk.text for chunk in chunks])
        except EmbeddingError as exc:
            raise SyncOperationError(SyncStage.EMBEDDING, str(exc)) from exc
        if len(vectors) != len(chunks):
            raise SyncOperationError(
                SyncStage.EMBEDDING, "embedding response does not match the chunks"
            )
        if not vectors[0] or any(len(vector) != len(vectors[0]) for vector in vectors):
            raise SyncOperationError(
                SyncStage.EMBEDDING, "embedding response has inconsistent dimensions"
            )
        return vectors

    def _discard(self, document: Document, chunks: Sequence[Chunk]) -> tuple[str, ...]:
        try:
            self._index.delete_chunks({chunk.id for chunk in chunks})
        except SyncOperationError as exc:
            return (f"partial upload cleanup failed for {document.filename}: {exc}",)
        return ()

    @staticmethod
    def _split_textless(
        document: Document, pages: Sequence[Page]
    ) -> tuple[tuple[Page, ...], tuple[SkippedPage, ...]]:
        usable = tuple(page for page in pages if page.text.strip())
        skipped = tuple(
            SkippedPage(
                source_path=document.source_path,
                viewer_page=page.viewer_page,
                page_label=page.label,
                reason="textless page",
            )
            for page in pages
            if not page.text.strip()
        )
        return usable, skipped

    @staticmethod
    def _previous_hash(
        versions: Sequence[IndexedDocumentVersion], current_hash: str
    ) -> str | None:
        return next(
            (
                version.content_hash
                for version in versions
                if version.content_hash != current_hash
            ),
            versions[0].content_hash if versions else None,
        )

    @staticmethod
    def _change(
        document: Document,
        action: SyncAction,
        outcome: SyncOutcome,
        previous_hash: str | None,
    ) -> SyncChange:
        return SyncChange(
            action=action,
            outcome=outcome,
            source_path=document.source_path,
            content_hash=document.content_hash,
            previous_content_hash=previous_hash,
        )

    @staticmethod
    def _removal_change(
        version: IndexedDocumentVersion, outcome: SyncOutcome
    ) -> SyncChange:
        return SyncChange(
            action=SyncAction.REMOVE,
            outcome=outcome,
            source_path=version.source_path,
            previous_content_hash=version.content_hash,
        )
