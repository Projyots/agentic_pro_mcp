"""
Tests for LoopGuard and retry decorator.
"""
from unittest.mock import MagicMock

import pytest

from src.agent.loop_guard import LoopGuard
from src.agent.retry import with_retry

# ── LoopGuard ─────────────────────────────────────────────────────────────────

def test_loop_guard_allows_within_limit():
    guard = LoopGuard(max_repeats=2)
    guard.check("rag_search", "vacation policy")
    guard.check("rag_search", "vacation policy")   # 2nd call — still allowed


def test_loop_guard_raises_on_third_repeat():
    guard = LoopGuard(max_repeats=2)
    guard.check("rag_search", "vacation policy")
    guard.check("rag_search", "vacation policy")
    with pytest.raises(RuntimeError, match="Loop detected"):
        guard.check("rag_search", "vacation policy")


def test_loop_guard_different_inputs_not_flagged():
    guard = LoopGuard(max_repeats=2)
    guard.check("rag_search", "vacation policy")
    guard.check("rag_search", "maternity leave")   # different input — fine
    guard.check("rag_search", "vacation policy")   # back to first — still fine


def test_loop_guard_different_tools_not_flagged():
    guard = LoopGuard(max_repeats=2)
    guard.check("rag_search", "query")
    guard.check("web_search", "query")             # same input, different tool — fine


def test_loop_guard_reset_clears_counts():
    guard = LoopGuard(max_repeats=2)
    guard.check("rag_search", "query")
    guard.check("rag_search", "query")
    guard.reset()
    guard.check("rag_search", "query")             # should not raise after reset


# ── Retry decorator ───────────────────────────────────────────────────────────

def test_retry_succeeds_on_first_attempt():
    mock = MagicMock(return_value="ok")

    @with_retry(max_attempts=3, base_delay=0)
    def call():
        return mock()

    assert call() == "ok"
    assert mock.call_count == 1


def test_retry_retries_on_transient_error():
    call_count = 0

    @with_retry(max_attempts=3, base_delay=0)
    def call():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise Exception("rate limit exceeded")
        return "ok"

    assert call() == "ok"
    assert call_count == 3


def test_retry_raises_immediately_on_non_retryable():
    call_count = 0

    @with_retry(max_attempts=3, base_delay=0)
    def call():
        nonlocal call_count
        call_count += 1
        raise ValueError("Invalid API key")   # auth error — not retryable

    with pytest.raises(ValueError, match="Invalid API key"):
        call()

    assert call_count == 1   # no retries


def test_retry_raises_after_max_attempts():
    call_count = 0

    @with_retry(max_attempts=3, base_delay=0)
    def call():
        nonlocal call_count
        call_count += 1
        raise Exception("503 service unavailable")

    with pytest.raises(Exception, match="503"):
        call()

    assert call_count == 3   # tried all 3 attempts
