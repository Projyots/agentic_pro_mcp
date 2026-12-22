"""
Unit tests for RAG pipeline functions.
Uses mocks to avoid requiring live Azure credentials.
"""
import os
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

# Provide minimal env vars so Settings() can initialize without a .env file
os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")
os.environ.setdefault("AZURE_OPENAI_API_KEY", "fake-openai-key")
os.environ.setdefault("AZURE_SEARCH_ENDPOINT", "https://fake.search.windows.net")
os.environ.setdefault("AZURE_SEARCH_API_KEY", "fake-search-key")

# Clear the lru_cache so Settings() picks up the env vars above
from src.config import get_settings

get_settings.cache_clear()

# ── Test: safe calculator ──────────────────────────────────────────────────────
from src.agent.tools import _safe_eval  # noqa: E402


def test_safe_eval_basic():
    assert _safe_eval("2 + 2") == 4
    assert _safe_eval("10 * 5 / 2") == 25.0
    assert _safe_eval("sqrt(16)") == 4.0


def test_safe_eval_rejects_builtins():
    with pytest.raises(ValueError):
        _safe_eval("__import__('os').system('ls')")


def test_safe_eval_rejects_open():
    with pytest.raises(ValueError):
        _safe_eval("open('/etc/passwd').read()")


# ── Test: ingest_text ──────────────────────────────────────────────────────────

@patch("src.rag.pipeline._get_vector_store")
def test_ingest_text(mock_vs_factory):
    mock_vs = MagicMock()
    mock_vs_factory.return_value = mock_vs

    from src.rag.pipeline import ingest_text
    chunks = ingest_text("Hello world. " * 100, metadata={"source": "test.txt"})
    assert chunks > 0
    mock_vs.add_documents.assert_called_once()


# ── Test: retrieve ──────────────────────────────────────────────────────────────

@patch("src.rag.pipeline._get_vector_store")
def test_retrieve_returns_documents(mock_vs_factory):
    mock_vs = MagicMock()
    mock_vs.similarity_search.return_value = [
        Document(page_content="Policy section 1", metadata={"source": "policy.txt"}),
        Document(page_content="Policy section 2", metadata={"source": "policy.txt"}),
    ]
    mock_vs_factory.return_value = mock_vs

    from src.rag.pipeline import retrieve
    results = retrieve("what is the vacation policy?")
    assert len(results) == 2
    assert results[0].page_content == "Policy section 1"


@patch("src.rag.pipeline._get_vector_store")
def test_retrieve_empty_results(mock_vs_factory):
    mock_vs = MagicMock()
    mock_vs.similarity_search.return_value = []
    mock_vs_factory.return_value = mock_vs

    from src.rag.pipeline import retrieve
    results = retrieve("completely unknown topic xyz123")
    assert results == []


# ── Test: ingest_documents missing path ───────────────────────────────────────

def test_ingest_documents_missing_path():
    from src.rag.pipeline import ingest_documents
    with pytest.raises(FileNotFoundError):
        ingest_documents("/nonexistent/path/that/does/not/exist")
