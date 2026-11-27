from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from gateway_failures import openai_errors

from rag.config import AppConfig, GenerationConfig
from rag.infrastructure.embeddings import RouterAIEmbeddings
from rag.ports import EmbeddingError


def embeddings() -> RouterAIEmbeddings:
    return RouterAIEmbeddings(
        AppConfig(
            corpus_path=Path("examples"),
            generation_model="vendor/generation",
            embedding_model="vendor/embedding",
            generation=GenerationConfig(
                reasoning_effort="low", temperature=0.2, max_tokens=8192
            ),
            api_key="secret",
        )
    )


def test_routerai_embeddings_send_raw_strings() -> None:
    delegate = embeddings()._delegate

    assert delegate.check_embedding_ctx_length is False
    assert delegate.model_kwargs["encoding_format"] == "float"


class FailingDelegate:
    def __init__(self, failure: Exception) -> None:
        self.failure = failure

    def embed_documents(self, texts: Any) -> Any:
        raise self.failure

    def embed_query(self, text: str) -> Any:
        raise self.failure


@pytest.mark.parametrize(
    ("failure", "expected"),
    openai_errors(),
    ids=["auth", "rate-limit", "timeout", "connection"],
)
def test_embedding_names_the_gateway_failure_without_leaking_it(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, expected: str
) -> None:
    monkeypatch.setattr(
        "rag.infrastructure.embeddings.OpenAIEmbeddings",
        lambda **_: FailingDelegate(failure),
    )
    subject = embeddings()

    with pytest.raises(EmbeddingError, match=expected) as documents:
        subject.embed_documents(["text"])
    with pytest.raises(EmbeddingError, match=expected) as query:
        subject.embed_query("text")

    assert "sk-leaked" not in str(documents.value) + str(query.value)


def test_unrecognised_embedding_failure_keeps_the_generic_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rag.infrastructure.embeddings.OpenAIEmbeddings",
        lambda **_: FailingDelegate(ValueError("sk-leaked")),
    )
    subject = embeddings()

    with pytest.raises(EmbeddingError) as error:
        subject.embed_query("text")

    assert str(error.value) == "RouterAI query embedding failed"


def serve(
    monkeypatch: pytest.MonkeyPatch, responses: Iterable[httpx2.Response]
) -> list[httpx2.Request]:
    replies = iter(responses)
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return next(replies)

    real_client = openai.OpenAI

    def client(**kwargs: Any) -> openai.OpenAI:
        kwargs["http_client"] = httpx2.Client(transport=httpx2.MockTransport(handle))
        return real_client(**kwargs)

    monkeypatch.setattr("openai.OpenAI", client)
    return requests


def vectors(*rows: list[float]) -> httpx2.Response:
    data = [
        {"object": "embedding", "index": index, "embedding": row}
        for index, row in enumerate(rows)
    ]
    return httpx2.Response(
        200, json={"object": "list", "data": data, "model": "vendor/embedding"}
    )


@pytest.mark.xfail(strict=True, reason="no retry on a 200 response without vectors")
def test_query_embedding_retries_a_response_without_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = serve(
        monkeypatch,
        [httpx2.Response(200, json={"error": {"message": "upstream"}}), vectors([0.5])],
    )

    assert embeddings().embed_query("question") == [0.5]
    assert len(requests) == 2
