from __future__ import annotations

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

REJECTED_KEY_MESSAGE = "RouterAI rejected ROUTERAI_API_KEY"


def cannot_connect_message(exc: Exception) -> str:
    return f"cannot connect to Model Gateway: {exc.__class__.__name__}"


def openai_failure_reason(exc: Exception) -> str | None:
    """A safe-to-display cause for the OpenAI client errors worth telling apart."""
    if isinstance(exc, AuthenticationError):
        return REJECTED_KEY_MESSAGE
    if isinstance(exc, RateLimitError):
        return "RouterAI rate limit prevented the request"
    # The timeout error subclasses the connection error, so it must come first.
    if isinstance(exc, APITimeoutError):
        return "RouterAI request timed out"
    if isinstance(exc, APIConnectionError):
        return cannot_connect_message(exc)
    return None
