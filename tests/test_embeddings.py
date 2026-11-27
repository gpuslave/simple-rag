import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import openai
import pytest
from gateway_failures import openai_errors

from rag.config import AppConfig, GenerationConfig
from rag.infrastructure.embeddings import RouterAIEmbeddings
from rag.ports import EmbeddingError

Handler = Callable[[httpx2.Request], httpx2.Response]


def embeddings(
    *, client: object = None, sleep: Callable[[float], None] = lambda _: None
) -> RouterAIEmbeddings:
    return RouterAIEmbeddings(
        AppConfig(
            corpus_path=Path("examples"),
            generation_model="vendor/generation",
            embedding_model="vendor/embedding",
            generation=GenerationConfig(
                reasoning_effort="low", temperature=0.2, max_tokens=8192
            ),
            api_key="secret",
        ),
        client=cast("openai.OpenAI | None", client),
        sleep=sleep,
    )


def serve(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> list[httpx2.Request]:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return handler(request)

    real_client = openai.OpenAI

    def client(**kwargs: Any) -> openai.OpenAI:
        kwargs["http_client"] = httpx2.Client(transport=httpx2.MockTransport(handle))
        return real_client(**kwargs)

    monkeypatch.setattr("openai.OpenAI", client)
    return requests


def replay(*responses: httpx2.Response) -> Handler:
    replies = iter(responses)
    return lambda _: next(replies)


def inputs(request: httpx2.Request) -> list[str]:
    return cast(list[str], json.loads(request.content)["input"])


def embedding_body(data: Any) -> dict[str, Any]:
    return {"object": "list", "data": data, "model": "vendor/embedding"}


def vectors(*rows: list[float]) -> httpx2.Response:
    data = [
        {"object": "embedding", "index": index, "embedding": row}
        for index, row in enumerate(rows)
    ]
    return httpx2.Response(200, json=embedding_body(data))


def status(code: int, headers: dict[str, str] | None = None) -> httpx2.Response:
    return httpx2.Response(
        code, json={"error": {"message": "upstream detail"}}, headers=headers
    )


def test_routerai_embeddings_send_raw_strings_as_floats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = serve(monkeypatch, replay(vectors([1.0], [2.0])))

    embeddings().embed_documents(["first text", "second text"])

    (request,) = requests
    assert json.loads(request.content) == {
        "input": ["first text", "second text"],
        "model": "vendor/embedding",
        "encoding_format": "float",
    }


def test_query_embedding_retries_a_response_without_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = serve(
        monkeypatch,
        replay(
            httpx2.Response(200, json={"error": {"message": "upstream"}}),
            vectors([0.5]),
        ),
    )

    assert embeddings().embed_query("question") == [0.5]
    assert len(requests) == 2


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "upstream"}},
        embedding_body(None),
        embedding_body([]),
        embedding_body(
            [
                {"object": "embedding", "index": 0, "embedding": [1.0]},
                {"object": "embedding", "index": 1, "embedding": [2.0]},
            ]
        ),
        embedding_body([{"object": "embedding", "index": 0, "embedding": []}]),
    ],
    ids=["error-body", "null-data", "empty-data", "wrong-count", "empty-vector"],
)
def test_response_without_usable_vectors_is_named_after_retries(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]
) -> None:
    requests = serve(monkeypatch, lambda _: httpx2.Response(200, json=body))

    with pytest.raises(EmbeddingError) as error:
        embeddings().embed_query("question")

    assert str(error.value) == (
        "RouterAI query embedding failed: RouterAI returned no embeddings"
        " after 4 attempts"
    )
    assert len(requests) == 4


def test_persistent_server_error_is_named_after_four_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = serve(monkeypatch, lambda _: status(502))
    sleeps: list[float] = []

    with pytest.raises(EmbeddingError) as error:
        embeddings(sleep=sleeps.append).embed_query("question")

    assert str(error.value) == (
        "RouterAI query embedding failed: RouterAI returned HTTP 502 after 4 attempts"
    )
    assert "upstream detail" not in str(error.value)
    assert len(requests) == 4
    assert sleeps == pytest.approx([0.5, 1.0, 2.0], rel=0.25)


def test_rejected_key_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(monkeypatch, lambda _: status(401))

    with pytest.raises(EmbeddingError) as error:
        embeddings().embed_query("question")

    assert str(error.value) == (
        "RouterAI query embedding failed: RouterAI rejected ROUTERAI_API_KEY"
    )
    assert len(requests) == 1


@pytest.mark.parametrize("code", [400, 404, 422])
def test_client_error_is_named_without_a_retry(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    requests = serve(monkeypatch, lambda _: status(code))

    with pytest.raises(EmbeddingError) as error:
        embeddings().embed_documents(["text"])

    assert str(error.value) == (
        f"RouterAI document embedding failed: RouterAI returned HTTP {code}"
    )
    assert len(requests) == 1


def test_rate_limit_waits_as_long_as_the_gateway_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve(monkeypatch, replay(status(429, {"Retry-After": "3"}), vectors([0.5])))
    sleeps: list[float] = []

    assert embeddings(sleep=sleeps.append).embed_query("question") == [0.5]
    assert sleeps == [3.0]


def test_documents_are_sent_in_batches_of_64(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = serve(
        monkeypatch,
        lambda request: vectors(*([float(text)] for text in inputs(request))),
    )
    texts = [str(number) for number in range(130)]

    result = embeddings().embed_documents(texts)

    assert [len(inputs(request)) for request in requests] == [64, 64, 2]
    assert result == [[float(number)] for number in range(130)]


def test_vectors_follow_input_order_when_the_gateway_shuffles_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shuffled = [
        {"object": "embedding", "index": 2, "embedding": [3.0]},
        {"object": "embedding", "index": 0, "embedding": [1.0]},
        {"object": "embedding", "index": 1, "embedding": [2.0]},
    ]
    serve(monkeypatch, lambda _: httpx2.Response(200, json=embedding_body(shuffled)))

    assert embeddings().embed_documents(["a", "b", "c"]) == [[1.0], [2.0], [3.0]]


def failing_client(failure: Exception) -> object:
    def create(**_: Any) -> Any:
        raise failure

    return SimpleNamespace(embeddings=SimpleNamespace(create=create))


@pytest.mark.parametrize(
    ("failure", "expected"),
    openai_errors(),
    ids=["auth", "rate-limit", "timeout", "connection"],
)
def test_embedding_names_the_gateway_failure_without_leaking_it(
    failure: Exception, expected: str
) -> None:
    subject = embeddings(client=failing_client(failure))

    with pytest.raises(EmbeddingError, match=expected) as documents:
        subject.embed_documents(["text"])
    with pytest.raises(EmbeddingError, match=expected) as query:
        subject.embed_query("text")

    assert "sk-leaked" not in str(documents.value) + str(query.value)


def test_unrecognised_embedding_failure_keeps_the_generic_text() -> None:
    subject = embeddings(client=failing_client(ValueError("sk-leaked")))

    with pytest.raises(EmbeddingError) as error:
        subject.embed_query("text")

    assert str(error.value) == "RouterAI query embedding failed"
