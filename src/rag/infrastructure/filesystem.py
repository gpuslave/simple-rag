from __future__ import annotations

import hashlib
import os
from pathlib import Path

from rag.domain import Document
from rag.domain.identity import document_id
from rag.ports import CorpusSourceError


class LocalCorpusSource:
    def __init__(self, corpus_path: Path) -> None:
        self._corpus_path = corpus_path

    def discover(self) -> tuple[Document, ...]:
        if not self._corpus_path.is_dir():
            raise CorpusSourceError(
                "corpus directory does not exist or is not a directory: "
                f"{self._corpus_path}"
            )
        try:
            candidates: list[Path] = []
            for root, directories, filenames in os.walk(
                self._corpus_path, onerror=_raise, followlinks=False
            ):
                root_path = Path(root)
                directories[:] = [
                    name for name in directories if not (root_path / name).is_symlink()
                ]
                candidates.extend(
                    path
                    for name in filenames
                    if (path := root_path / name).suffix.lower() == ".pdf"
                    and not path.is_symlink()
                )
            candidates.sort(
                key=lambda path: (
                    path.relative_to(self._corpus_path).as_posix().casefold()
                )
            )
            documents = []
            for candidate in candidates:
                canonical = candidate.resolve(strict=True)
                documents.append(
                    Document(
                        id=document_id(canonical),
                        source_path=canonical,
                        filename=canonical.name,
                        content_hash=_content_sha256(canonical),
                    )
                )
            return tuple(documents)
        except OSError as exc:
            raise CorpusSourceError(
                f"cannot read the configured corpus: {exc.filename or self._corpus_path}"
            ) from exc


def _raise(error: OSError) -> None:
    # os.walk skips unreadable directories by default, which would make their
    # PDFs look deleted.
    raise error


def _content_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
