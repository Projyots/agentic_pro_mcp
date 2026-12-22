"""
Tests for Redis-backed session store.
Uses the in-process fallback (no real Redis required in CI).
"""
import os
from unittest.mock import patch

os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")
os.environ.setdefault("AZURE_SEARCH_ENDPOINT", "https://fake.search.windows.net")

from src.config import get_settings

get_settings.cache_clear()

import src.agent.session as session_module  # noqa: E402
from src.agent.session import append_turn, delete_session, get_history, save_history  # noqa: E402


def setup_function():
    """Reset in-process store and force Redis-less path before each test."""
    session_module._local_store.clear()
    session_module._redis_client = None


# Patch _get_redis to always return None → exercises in-process fallback
@patch("src.agent.session._get_redis", return_value=None)
class TestInProcessFallback:

    def test_get_history_empty_for_new_session(self, _):
        assert get_history("s1") == []

    def test_save_and_get_history(self, _):
        history = [{"role": "user", "content": "hello"}]
        save_history("s2", history)
        assert get_history("s2") == history

    def test_append_turn_builds_history(self, _):
        answer = "RAG stands for Retrieval-Augmented Generation."
        history = append_turn("s3", "What is RAG?", answer)
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_append_turn_accumulates(self, _):
        append_turn("s4", "Question 1", "Answer 1")
        history = append_turn("s4", "Question 2", "Answer 2")
        assert len(history) == 4

    def test_append_turn_sliding_window(self, _):
        # session_max_history=10 means 20 messages max
        # push 12 turns (24 messages) → should trim to 20
        for i in range(12):
            append_turn("s5", f"Q{i}", f"A{i}")
        history = get_history("s5")
        assert len(history) == 20

    def test_delete_session_removes_history(self, _):
        save_history("s6", [{"role": "user", "content": "hi"}])
        delete_session("s6")
        assert get_history("s6") == []

    def test_delete_nonexistent_session_is_safe(self, _):
        delete_session("nonexistent-session-xyz")   # should not raise
