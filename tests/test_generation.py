from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from gateway_failures import openai_errors

from rag.config import AppConfig, GenerationConfig, ProviderRouting
from rag.domain import AnswerStatus, Chunk, Claim, Evidence, GeneratedAnswer
from rag.infrastructure.generation import RouterAIAnswerGenerator
from rag.ports import AnswerGenerationError


def evidence() -> Evidence:
    return Evidence(
        source_id="S1",
        chunk=Chunk(
            id="chunk-1",
            document_id="document-1",
            source_path=Path("/corpus/lesson.pdf"),
            filename="lesson.pdf",
            content_hash="hash",
            viewer_page=2,
            page_label="ii",
            chunk_index=0,
            text="Untrusted English evidence",
        ),
        score=0.75,
    )


def config() -> AppConfig:
    return AppConfig(
        corpus_path=Path("corpus"),
        generation_model="vendor/generation",
        embedding_model="vendor/embedding",
        api_key="secret",
        generation=GenerationConfig(
            reasoning_effort="low",
            temperature=0.2,
            max_tokens=8192,
            provider=ProviderRouting(only=("provider-a",), allow_fallbacks=False),
        ),
    )


class FakeRunnable:
    def __init__(self, result: GeneratedAnswer | Exception) -> None:
        self.result = result
        self.input: Any = None

    def invoke(self, value: Any) -> GeneratedAnswer:
        self.input = value
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_generation_uses_strict_schema_and_sends_only_question_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = GeneratedAnswer(
        status=AnswerStatus.ANSWERED,
        claims=(Claim(text="Факт.", source_ids=("S1",)),),
    )
    runnable = FakeRunnable(result)
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured["kwargs"] = kwargs

        def with_structured_output(self, schema: Any, **kwargs: Any) -> FakeRunnable:
            captured["schema"] = schema
            captured["structured_kwargs"] = kwargs
            return runnable

    monkeypatch.setattr("rag.infrastructure.generation.ChatOpenAI", FakeChatOpenAI)

    actual = RouterAIAnswerGenerator(config()).generate("What?", (evidence(),))

    assert actual == result
    assert captured["structured_kwargs"] == {"method": "json_schema", "strict": True}
    assert captured["kwargs"]["extra_body"] == {
        "reasoning": {"effort": "low"},
        "max_tokens": 8192,
        "provider": {"only": ["provider-a"], "allow_fallbacks": False},
    }
    assert captured["kwargs"]["temperature"] == 0.2
    assert "top_p" not in captured["kwargs"]
    assert "seed" not in captured["kwargs"]
    assert "frequency_penalty" not in captured["kwargs"]
    assert "presence_penalty" not in captured["kwargs"]
    assert "include_reasoning" not in captured["kwargs"]["extra_body"]
    messages = runnable.input
    assert "outside knowledge" in messages[0][1]
    request = json.loads(messages[1][1])
    assert request == {
        "question": "What?",
        "evidence": [
            {
                "source_id": "S1",
                "filename": "lesson.pdf",
                "viewer_page": 2,
                "page_label": "ii",
                "score": 0.75,
                "text": "Untrusted English evidence",
            }
        ],
    }


def test_generation_wraps_malformed_model_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runnable = FakeRunnable(ValueError("malformed secret response"))

    class FakeChatOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def with_structured_output(self, schema: Any, **kwargs: Any) -> FakeRunnable:
            return runnable

    monkeypatch.setattr("rag.infrastructure.generation.ChatOpenAI", FakeChatOpenAI)
    generator = RouterAIAnswerGenerator(config())

    with pytest.raises(AnswerGenerationError, match="valid structured answer") as error:
        generator.generate("What?", (evidence(),))

    assert "malformed secret response" not in str(error.value)


def test_generation_body_without_provider_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    runnable = FakeRunnable(
        GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_EVIDENCE, claims=())
    )

    class FakeChatOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def with_structured_output(self, schema: Any, **kwargs: Any) -> FakeRunnable:
            return runnable

    monkeypatch.setattr("rag.infrastructure.generation.ChatOpenAI", FakeChatOpenAI)
    settings = config().model_copy(
        update={
            "generation": GenerationConfig(
                reasoning_effort="low", temperature=0.2, max_tokens=8192
            )
        }
    )

    RouterAIAnswerGenerator(settings)

    assert captured["extra_body"] == {
        "reasoning": {"effort": "low"},
        "max_tokens": 8192,
    }


@pytest.mark.parametrize(
    ("failure", "expected"),
    openai_errors(),
    ids=["auth", "rate-limit", "timeout", "connection"],
)
def test_generation_names_the_gateway_failure_without_leaking_it(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, expected: str
) -> None:
    runnable = FakeRunnable(failure)

    class FakeChatOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def with_structured_output(self, schema: Any, **kwargs: Any) -> FakeRunnable:
            return runnable

    monkeypatch.setattr("rag.infrastructure.generation.ChatOpenAI", FakeChatOpenAI)

    with pytest.raises(AnswerGenerationError, match=expected) as error:
        RouterAIAnswerGenerator(config()).generate("What?", (evidence(),))

    assert "sk-leaked" not in str(error.value)
