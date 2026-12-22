"""
Token-aware rate limiter using tiktoken.

Tracks token usage per session/user within a sliding time window.
Prevents runaway costs by rejecting requests that would exceed the budget.
"""
from __future__ import annotations

import threading
import time

import tiktoken

from src.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# GPT-4o uses the cl100k_base tokenizer
_encoding: tiktoken.Encoding | None = None


def _get_encoding() -> tiktoken.Encoding:
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.encoding_for_model("gpt-4o")
    return _encoding


def count_tokens(text: str) -> int:
    """Count the number of tokens in a string using tiktoken."""
    return len(_get_encoding().encode(text))


def estimate_chat_tokens(
    query: str,
    chat_history: list[dict] | None = None,
) -> int:
    """
    Estimate total tokens for a chat request.
    Includes: system prompt (~200 tokens) + history + query.
    """
    total = 200  # system prompt overhead
    total += count_tokens(query)
    for msg in chat_history or []:
        total += count_tokens(msg.get("content", ""))
        total += 4  # role/name/separator overhead per message
    return total


class TokenRateLimiter:
    """
    Sliding-window token rate limiter.

    Tracks tokens consumed per key (session_id / user_id) over a time window.
    Rejects requests that would push usage over the limit.
    """

    def __init__(
        self,
        max_tokens_per_window: int = 100_000,
        window_seconds: int = 3600,
    ):
        self.max_tokens = max_tokens_per_window
        self.window_seconds = window_seconds
        self._usage: dict[str, list[tuple[float, int]]] = {}
        self._lock = threading.Lock()

    def _evict_expired(self, key: str) -> None:
        cutoff = time.monotonic() - self.window_seconds
        if key in self._usage:
            self._usage[key] = [
                (ts, tokens) for ts, tokens in self._usage[key] if ts > cutoff
            ]

    def get_usage(self, key: str) -> int:
        """Return total tokens used by key in the current window."""
        with self._lock:
            self._evict_expired(key)
            return sum(t for _, t in self._usage.get(key, []))

    def check(self, key: str, estimated_tokens: int) -> dict:
        """
        Check if a request is within the rate limit.
        Returns: {"allowed": bool, "current_usage": int, "limit": int, "remaining": int}
        """
        with self._lock:
            self._evict_expired(key)
            current = sum(t for _, t in self._usage.get(key, []))
            remaining = max(0, self.max_tokens - current)
            allowed = (current + estimated_tokens) <= self.max_tokens

            if not allowed:
                logger.warning(
                    "Rate limit exceeded",
                    extra={
                        "key": key,
                        "current": current,
                        "estimated": estimated_tokens,
                        "limit": self.max_tokens,
                    },
                )

            return {
                "allowed": allowed,
                "current_usage": current,
                "limit": self.max_tokens,
                "remaining": remaining,
                "estimated_tokens": estimated_tokens,
            }

    def record(self, key: str, tokens_used: int) -> None:
        """Record actual tokens consumed after a successful request."""
        with self._lock:
            if key not in self._usage:
                self._usage[key] = []
            self._usage[key].append((time.monotonic(), tokens_used))

    def reset(self, key: str) -> None:
        """Clear usage for a key — for admin/testing."""
        with self._lock:
            self._usage.pop(key, None)


# ── Module-level singleton ────────────────────────────────────────────────────
_limiter: TokenRateLimiter | None = None


def get_rate_limiter() -> TokenRateLimiter:
    global _limiter
    if _limiter is None:
        s = get_settings()
        _limiter = TokenRateLimiter(
            max_tokens_per_window=s.rate_limit_tokens_per_hour,
            window_seconds=3600,
        )
    return _limiter
