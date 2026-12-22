"""
Unit tests for agent tools.
"""
import os
from unittest.mock import MagicMock, patch

# Provide minimal env vars so Settings() can initialize without a .env file
os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")
os.environ.setdefault("AZURE_OPENAI_API_KEY", "fake-openai-key")
os.environ.setdefault("AZURE_SEARCH_ENDPOINT", "https://fake.search.windows.net")
os.environ.setdefault("AZURE_SEARCH_API_KEY", "fake-search-key")

from src.config import get_settings

get_settings.cache_clear()

from src.agent.tools import calculator  # noqa: E402

# ── Calculator tool ────────────────────────────────────────────────────────────

def test_calculator_addition():
    result = calculator.invoke("5 + 3")
    assert result == "8"


def test_calculator_percentage():
    result = calculator.invoke("(200 * 15) / 100")
    assert result == "30.0"


def test_calculator_sqrt():
    result = calculator.invoke("sqrt(144)")
    assert result == "12.0"


def test_calculator_invalid_expression():
    result = calculator.invoke("not_a_number + 5")
    assert "error" in result.lower()


def test_calculator_injection_attempt():
    result = calculator.invoke("__import__('os')")
    assert "error" in result.lower()


# ── RAG search tool (mocked) ───────────────────────────────────────────────────

@patch("src.agent.tools.retrieve")
def test_rag_search_returns_formatted_results(mock_retrieve):
    from langchain_core.documents import Document
    mock_retrieve.return_value = [
        Document(
            page_content="Employees get 20 days of PTO per year.",
            metadata={"source": "hr_policy.txt", "page": 3},
        )
    ]
    from src.agent.tools import rag_search
    result = rag_search.invoke("vacation days")
    assert "hr_policy.txt" in result
    assert "20 days" in result


@patch("src.agent.tools.retrieve")
def test_rag_search_no_results(mock_retrieve):
    mock_retrieve.return_value = []
    from src.agent.tools import rag_search
    result = rag_search.invoke("something completely unknown")
    assert "No relevant documents" in result


# ── Document summarizer tool (mocked LLM) ─────────────────────────────────────

@patch("src.agent.tools._get_llm")
def test_document_summarizer(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="• Key point 1\n• Key point 2")
    mock_get_llm.return_value = mock_llm

    from src.agent.tools import document_summarizer
    result = document_summarizer.invoke("This is a long document. " * 20)
    assert "Key point" in result


def test_document_summarizer_too_short():
    from src.agent.tools import document_summarizer
    result = document_summarizer.invoke("Hi")
    assert "too short" in result.lower()
