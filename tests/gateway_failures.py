# openai 3.x builds its errors from httpx2 types, not httpx.
import httpx2
import openai


def openai_errors() -> list[tuple[Exception, str]]:
    request = httpx2.Request("POST", "https://gateway.test/chat/completions")
    return [
        (
            openai.AuthenticationError(
                "bad key sk-leaked",
                response=httpx2.Response(401, request=request),
                body=None,
            ),
            "rejected ROUTERAI_API_KEY",
        ),
        (
            openai.RateLimitError(
                "slow down sk-leaked",
                response=httpx2.Response(429, request=request),
                body=None,
            ),
            "rate limit",
        ),
        (openai.APITimeoutError(request=request), "timed out"),
        (openai.APIConnectionError(request=request), "cannot connect"),
    ]
