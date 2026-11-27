"""End-to-end `rag sync`, `rag ask` and `rag chat` behaviour against a real local index.

Only the RouterAI clients are replaced; PDFs, discovery, extraction, chunking,
Qdrant and the CLI are real.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

import pymupdf
import pytest
from qdrant_client import QdrantClient
from typer.testing import CliRunner, Result

from rag.cli import app
from rag.domain import AnswerStatus, Claim, GeneratedAnswer

ENV = {"ROUTERAI_API_KEY": "secret"}
BUSY = "error: the local index is in use by another rag process\n"
HOLD_INDEX = (
    "import sys\n"
    "from qdrant_client import QdrantClient\n"
    "client = QdrantClient(path=sys.argv[1])\n"
    "print('locked', flush=True)\n"
    "sys.stdin.read()\n"
    "client.close()\n"
)

runner = CliRunner()


class FakeOpenAIEmbeddings:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []
        self.queries: list[str] = []
        self.fail = False

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("upstream detail that must not be shown")
        self.batches.append(list(texts))
        return [[float(len(text)), float(text.count("alpha")), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0, 1.0, 1.0]


class UnusedChatModel:
    def __init__(self, **_: Any) -> None:
        pass

    def with_structured_output(self, *_: Any, **__: Any) -> UnusedChatModel:
        return self

    def invoke(self, _: Any) -> Any:
        raise AssertionError("generation must not be called")


@pytest.fixture
def embeddings(monkeypatch: pytest.MonkeyPatch) -> FakeOpenAIEmbeddings:
    fake = FakeOpenAIEmbeddings()
    monkeypatch.setattr(
        "rag.infrastructure.embeddings.OpenAIEmbeddings", lambda **_: fake
    )
    monkeypatch.setattr("rag.infrastructure.generation.ChatOpenAI", UnusedChatModel)
    return fake


def make_pdf(path: Path, pages: Sequence[str]) -> None:
    pdf = pymupdf.open()  # type: ignore[no-untyped-call]
    for text in pages:
        page = pdf.new_page()
        if text:
            page.insert_textbox((50, 50, 550, 800), text, fontsize=9)
    pdf.save(path)  # type: ignore[no-untyped-call]
    pdf.close()  # type: ignore[no-untyped-call]


def words(count: int) -> str:
    return " ".join(f"word{index}" for index in range(count))


def write_config(
    tmp_path: Path,
    corpus: Path,
    *,
    state: Path | None = None,
    size: int = 800,
    overlap: int = 100,
) -> Path:
    state = state or tmp_path / "state"
    path = tmp_path / f"rag-{corpus.name}-{state.name}-{size}.toml"
    path.write_text(
        f'[corpus]\npath = "{corpus}"\n'
        '[models]\ngeneration = "a/b"\nembedding = "c/d"\n'
        f'[state]\npath = "{state}"\n'
        f"[chunking]\nsize = {size}\noverlap = {overlap}\n"
        '[generation]\nreasoning_effort = "low"\ntemperature = 0.2\n'
        "max_tokens = 100\n",
        encoding="utf-8",
    )
    return path


def sync(config: Path, *args: str) -> Result:
    return runner.invoke(app, ["sync", "--config", str(config), *args], env=ENV)


def ask(config: Path, question: str) -> Result:
    return runner.invoke(app, ["ask", question, "--config", str(config)], env=ENV)


def indexed_texts(state: Path) -> list[str]:
    client = QdrantClient(path=str(state / "qdrant"))
    try:
        if not client.collection_exists("chunks"):
            return []
        records, _ = client.scroll("chunks", limit=10_000, with_payload=True)
        return sorted(str((record.payload or {})["text"]) for record in records)
    finally:
        client.close()


@contextmanager
def held_index(state: Path) -> Iterator[None]:
    """Keep the embedded index open in another process, like a running `rag`."""
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLD_INDEX, str(state / "qdrant")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline() == "locked\n"
        yield
    finally:
        holder.communicate(input="", timeout=30)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    path = tmp_path / "corpus"
    path.mkdir()
    return path


def test_busy_index_gives_a_clean_sync_error(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    make_pdf(corpus / "doc.pdf", ["alpha evidence"])
    config = write_config(tmp_path, corpus)
    assert sync(config).exit_code == 0

    with held_index(tmp_path / "state"):
        result = sync(config)

    assert result.exit_code == 1
    assert result.stderr == BUSY
    assert indexed_texts(tmp_path / "state") == ["alpha evidence"]


def test_busy_index_gives_a_clean_ask_error_before_any_embedding(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    make_pdf(corpus / "doc.pdf", ["alpha evidence"])
    config = write_config(tmp_path, corpus)
    assert sync(config).exit_code == 0

    with held_index(tmp_path / "state"):
        result = ask(config, "What is alpha?")

    assert result.exit_code == 1
    assert result.stderr == BUSY
    assert embeddings.queries == []


def test_ask_without_a_collection_spends_no_embedding_call(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    (tmp_path / "state" / "qdrant").mkdir(parents=True)
    config = write_config(tmp_path, corpus)

    result = ask(config, "What is alpha?")

    assert result.exit_code == 1
    assert result.stderr == "error: local index is missing; run rag sync first\n"
    assert embeddings.queries == []


def fresh_index_texts(
    tmp_path: Path, corpus: Path, *, size: int = 800, overlap: int = 100
) -> list[str]:
    """What a first sync of the corpus into an empty index stores."""
    state = tmp_path / f"fresh-{size}"
    config = write_config(tmp_path, corpus, state=state, size=size, overlap=overlap)
    assert sync(config).exit_code == 0
    return indexed_texts(state)


def test_interrupted_replacement_converges_on_the_next_sync(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    pdf = corpus / "doc.pdf"
    make_pdf(pdf, ["old statement about alpha"])
    config = write_config(tmp_path, corpus)
    assert sync(config).exit_code == 0

    make_pdf(pdf, ["new statement about beta"])

    def fail_delete(*_: Any, **__: Any) -> None:
        raise RuntimeError("simulated crash before the old version is removed")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(QdrantClient, "delete", fail_delete)
        assert sync(config).exit_code == 1
    batches_after_interruption = len(embeddings.batches)

    assert sync(config).exit_code == 0
    assert sync(config).exit_code == 0

    assert indexed_texts(tmp_path / "state") == ["new statement about beta"]
    assert len(embeddings.batches) == batches_after_interruption


def test_chunking_change_replaces_the_previous_chunking(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    make_pdf(corpus / "doc.pdf", [words(400)])
    assert sync(write_config(tmp_path, corpus, size=40, overlap=5)).exit_code == 0

    rechunked = write_config(tmp_path, corpus, size=400, overlap=50)
    assert sync(rechunked).exit_code == 0
    again = sync(rechunked, "--json")

    assert indexed_texts(tmp_path / "state") == fresh_index_texts(
        tmp_path, corpus, size=400, overlap=50
    )
    assert '"outcome": "skipped"' in again.stdout


def test_chunking_change_embeds_only_new_chunks(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    make_pdf(corpus / "doc.pdf", ["short alpha note", words(400)])
    assert sync(write_config(tmp_path, corpus, size=40, overlap=5)).exit_code == 0
    embeddings.batches.clear()

    assert sync(write_config(tmp_path, corpus, size=400, overlap=50)).exit_code == 0

    embedded = [text for batch in embeddings.batches for text in batch]
    assert embedded
    assert "short alpha note" not in embedded


def test_failed_reembedding_keeps_the_usable_version(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    make_pdf(corpus / "doc.pdf", [words(400)])
    assert sync(write_config(tmp_path, corpus, size=40, overlap=5)).exit_code == 0
    before = indexed_texts(tmp_path / "state")

    embeddings.fail = True
    result = sync(write_config(tmp_path, corpus, size=400, overlap=50))

    assert result.exit_code == 1
    assert "embedding: RouterAI document embedding failed" in result.stderr
    assert "upstream detail" not in result.output
    assert indexed_texts(tmp_path / "state") == before


def test_missing_corpus_directory_fails_without_touching_the_index(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    make_pdf(corpus / "doc.pdf", ["alpha evidence"])
    assert sync(write_config(tmp_path, corpus)).exit_code == 0

    typo = tmp_path / "corpsu"
    result = sync(write_config(tmp_path, typo))

    assert result.exit_code == 1
    assert result.stderr == (
        f"error: corpus directory does not exist or is not a directory: {typo}\n"
    )
    assert indexed_texts(tmp_path / "state") == ["alpha evidence"]


unreadable = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="needs enforced permissions"
)


@unreadable
def test_unreadable_subdirectory_fails_and_names_it(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    hidden = corpus / "sub"
    hidden.mkdir()
    make_pdf(corpus / "top.pdf", ["alpha top"])
    make_pdf(hidden / "inner.pdf", ["alpha inner"])
    config = write_config(tmp_path, corpus)
    assert sync(config).exit_code == 0

    hidden.chmod(0o000)
    try:
        result = sync(config)
    finally:
        hidden.chmod(0o755)

    assert result.exit_code == 1
    assert result.stderr == f"error: cannot read the configured corpus: {hidden}\n"
    assert indexed_texts(tmp_path / "state") == ["alpha inner", "alpha top"]


@unreadable
def test_unreadable_pdf_fails_and_names_it(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    locked = corpus / "locked.pdf"
    make_pdf(locked, ["alpha evidence"])
    locked.chmod(0o000)
    try:
        result = sync(write_config(tmp_path, corpus))
    finally:
        locked.chmod(0o644)

    assert result.exit_code == 1
    assert result.stderr == f"error: cannot read the configured corpus: {locked}\n"


def test_empty_corpus_keeps_the_index_unless_explicitly_allowed(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    make_pdf(corpus / "a.pdf", ["alpha first"])
    make_pdf(corpus / "b.pdf", ["alpha second"])
    config = write_config(tmp_path, corpus)
    assert sync(config).exit_code == 0
    for pdf in corpus.iterdir():
        pdf.unlink()

    refused = sync(config)
    allowed = sync(config, "--allow-empty-corpus")

    assert refused.exit_code == 1
    assert refused.stderr == (
        "error: the corpus has no PDFs but the index holds 2 documents; "
        "pass --allow-empty-corpus to remove them\n"
    )
    assert allowed.exit_code == 0
    assert indexed_texts(tmp_path / "state") == []


def test_textless_pdf_is_skipped_and_does_not_defer_removals(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    make_pdf(corpus / "gone.pdf", ["alpha evidence"])
    config = write_config(tmp_path, corpus)
    assert sync(config).exit_code == 0
    (corpus / "gone.pdf").unlink()
    make_pdf(corpus / "scan.pdf", ["", ""])

    first = sync(config)
    second = sync(config)

    assert first.exit_code == 0
    assert f"completed: remove: {corpus / 'gone.pdf'}" in first.stdout
    assert indexed_texts(tmp_path / "state") == []
    assert second.exit_code == 0
    assert f"skipped: skip: {corpus / 'scan.pdf'}" in second.stdout
    assert "warning: no indexable text found in scan.pdf" in second.stderr


def test_pdf_that_loses_its_text_has_its_old_chunks_removed(
    tmp_path: Path, corpus: Path, embeddings: FakeOpenAIEmbeddings
) -> None:
    pdf = corpus / "doc.pdf"
    make_pdf(pdf, ["alpha evidence"])
    config = write_config(tmp_path, corpus)
    assert sync(config).exit_code == 0
    make_pdf(pdf, [""])

    result = sync(config)

    assert result.exit_code == 0
    assert f"completed: update: {pdf}" in result.stdout
    assert "warning: no indexable text found in doc.pdf" in result.stderr
    assert indexed_texts(tmp_path / "state") == []


class TopicEmbeddings:
    """Places text about alpha and beta on separate axes; a question on its own."""

    @staticmethod
    def vector(text: str) -> list[float]:
        return [1.0, 0.0] if "alpha" in text else [0.0, 1.0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.vector(text)


class CitingChatModel:
    """A structured generator that cites the best-ranked evidence item, S1."""

    requests: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, **_: Any) -> None:
        pass

    def with_structured_output(self, *_: Any, **__: Any) -> CitingChatModel:
        return self

    def invoke(self, messages: Any) -> GeneratedAnswer:
        request = json.loads(messages[1][1])
        self.requests.append(request)
        best = request["evidence"][0]
        return GeneratedAnswer(
            status=AnswerStatus.ANSWERED,
            claims=(Claim(text=f"Ответ по {best['filename']}.", source_ids=("S1",)),),
        )


def test_chat_answers_are_independent_over_a_real_index(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    CitingChatModel.requests = []
    monkeypatch.setattr(
        "rag.infrastructure.embeddings.OpenAIEmbeddings", lambda **_: TopicEmbeddings()
    )
    monkeypatch.setattr("rag.infrastructure.generation.ChatOpenAI", CitingChatModel)
    make_pdf(corpus / "alpha.pdf", ["alpha facts"])
    make_pdf(corpus / "beta.pdf", ["beta facts"])
    config = write_config(tmp_path, corpus)
    assert sync(config).exit_code == 0

    result = runner.invoke(
        app,
        ["chat", "--config", str(config), "--json"],
        input="Tell me about alpha\nTell me about beta\n",
        env=ENV,
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    first, second = (json.loads(line) for line in result.stdout.splitlines())
    assert [c["filename"] for c in first["citations"]] == ["alpha.pdf"]
    assert [c["filename"] for c in second["citations"]] == ["beta.pdf"]
    assert [c["source_id"] for c in first["citations"] + second["citations"]] == [
        "S1",
        "S1",
    ]
    request_one, request_two = CitingChatModel.requests
    assert request_two["question"] == "Tell me about beta"
    assert [item["source_id"] for item in request_two["evidence"]] == ["S1", "S2"]
    assert [item["filename"] for item in request_two["evidence"]] == [
        "beta.pdf",
        "alpha.pdf",
    ]
    assert "Tell me about alpha" not in json.dumps(request_two)
    assert [item["filename"] for item in request_one["evidence"]] == [
        "alpha.pdf",
        "beta.pdf",
    ]
