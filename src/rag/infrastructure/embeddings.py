from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence

import openai

from rag.config import AppConfig
from rag.infrastructure.gateway_errors import openai_failure_reason
from rag.ports import EmbeddingError

BATCH_SIZE = 64
ATTEMPTS = 4
BACKOFF_SECONDS = (0.5, 1.0, 2.0)
MAX_RETRY_AFTER_SECONDS = 8.0


class _NoEmbeddings(Exception):
    pass


class RouterAIEmbeddings:
    def __init__(
        self,
        config: AppConfig,
        *,
        client: openai.OpenAI | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client or openai.OpenAI(
            base_url=config.gateway_base_url,
            api_key=config.api_key,
            timeout=30.0,
            max_retries=0,
        )
        self._model = config.embedding_model
        self._sleep = sleep

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        texts = list(texts)
        return [
            vector
            for start in range(0, len(texts), BATCH_SIZE)
            for vector in self._embed("document", texts[start : start + BATCH_SIZE])
        ]

    def embed_query(self, text: str) -> list[float]:
        return self._embed("query", [text])[0]

    def _embed(self, kind: str, texts: list[str]) -> list[list[float]]:
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._request(texts)
            except Exception as exc:
                if attempt == ATTEMPTS or not _retryable(exc):
                    raise EmbeddingError(_message(kind, exc, attempt)) from exc
                self._sleep(_delay(exc, attempt))

    def _request(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            input=texts, model=self._model, encoding_format="float"
        )
        data = sorted(response.data or [], key=lambda item: item.index)
        if [item.index for item in data] != list(range(len(texts))) or not all(
            item.embedding for item in data
        ):
            raise _NoEmbeddings
        return [list(item.embedding) for item in data]


def _retryable(exc: Exception) -> bool:
    if isinstance(
        exc, openai.APIConnectionError | openai.RateLimitError | _NoEmbeddings
    ):
        return True
    return isinstance(exc, openai.APIStatusError) and (
        exc.status_code in (408, 409) or exc.status_code >= 500
    )


def _delay(exc: Exception, attempt: int) -> float:
    if isinstance(exc, openai.RateLimitError):
        retry_after = _retry_after_seconds(exc.response.headers.get("retry-after"))
        if retry_after is not None:
            return retry_after
    backoff = BACKOFF_SECONDS[attempt - 1]
    return backoff + random.uniform(0.0, backoff / 4)


def _retry_after_seconds(header: str | None) -> float | None:
    try:
        seconds = float(header or "")
    except ValueError:
        return None
    if not math.isfinite(seconds):
        return None
    return min(max(seconds, 0.0), MAX_RETRY_AFTER_SECONDS)


def _message(kind: str, exc: Exception, attempts: int) -> str:
    message = f"RouterAI {kind} embedding failed"
    reason = _reason(exc)
    if reason is not None:
        message += f": {reason}"
    if attempts > 1:
        message += f" after {attempts} attempts"
    return message


def _reason(exc: Exception) -> str | None:
    if isinstance(exc, _NoEmbeddings):
        return "RouterAI returned no embeddings"
    reason = openai_failure_reason(exc)
    if reason is None and isinstance(exc, openai.APIStatusError):
        return f"RouterAI returned HTTP {exc.status_code}"
    return reason
