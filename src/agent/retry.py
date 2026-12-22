"""
Retry with exponential backoff for agent execution.
Handles transient Azure OpenAI errors (429 rate-limit, 503 service unavailable).
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from src.utils.logger import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable)

# Azure OpenAI error messages that are safe to retry
_RETRYABLE_MESSAGES = (
    "rate limit",
    "429",
    "503",
    "service unavailable",
    "timeout",
    "connection",
    "overloaded",
)


def _is_retryable(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(phrase in msg for phrase in _RETRYABLE_MESSAGES)


def with_retry(
    max_attempts: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 30.0,
) -> Callable[[F], F]:
    """
    Decorator — retries the wrapped function on transient Azure errors.

    Backoff schedule (base_delay=2):
        attempt 1 fails → wait 2s
        attempt 2 fails → wait 4s
        attempt 3 fails → raise

    Non-retryable errors (auth failures, bad input) are re-raised immediately.
    """
    def decorator(func: F) -> F:
        def wrapper(*args, **kwargs):
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    if not _is_retryable(exc) or attempt == max_attempts:
                        logger.error(
                            "Agent call failed — not retrying",
                            extra={"attempt": attempt, "error": str(exc)[:200]},
                        )
                        raise
                    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                    logger.warning(
                        "Transient error — retrying",
                        extra={
                            "attempt": attempt,
                            "max_attempts": max_attempts,
                            "delay_s": delay,
                            "error": str(exc)[:200],
                        },
                    )
                    time.sleep(delay)
            raise last_exc  # unreachable but satisfies type checker

        return wrapper  # type: ignore[return-value]
    return decorator  # type: ignore[return-value]
