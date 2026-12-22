"""
Tests for the LangGraph agent: message -> step mapping, and a full graph run
with a scripted fake model (no Azure calls).
"""
import os
from unittest.mock import patch

os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")
os.environ.setdefault("AZURE_OPENAI_API_KEY", "fake-openai-key")
os.environ.setdefault("AZURE_SEARCH_ENDPOINT", "https://fake.search.windows.net")
os.environ.setdefault("AZURE_SEARCH_API_KEY", "fake-search-key")

from src.config import get_settings  # noqa: E402

get_settings.cache_clear()

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langgraph.prebuilt import create_react_agent  # noqa: E402

from src.agent import agent as agent_module  # noqa: E402
from src.agent.tools import calculator  # noqa: E402


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written AI messages in order; ignores the input."""

    responses: list[AIMessage]
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        msg = self.responses[self.index]
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


# ── Pure helpers ───────────────────────────────────────────────────────────────

def test_extract_steps_pairs_calls_with_results():
    messages = [
        HumanMessage(content="what is 2+3"),
        _tool_call("calculator", {"expression": "2+3"}, "c1"),
        ToolMessage(content="5", tool_call_id="c1", name="calculator"),
        AIMessage(content="It is 5."),
    ]
    steps = agent_module.extract_steps(messages)
    assert steps == [{"tool": "calculator", "input": "2+3", "output": "5"}]


def test_extract_citations_dedupes_rag_sources():
    steps = [
        {
            "tool": "rag_search",
            "input": "pto",
            "output": "[1] Source: hr.txt\ntext\n[2] Source: hr.txt",
        },
        {"tool": "rag_search", "input": "remote", "output": "[1] Source: remote.txt"},
        {"tool": "calculator", "input": "1+1", "output": "[x] Source: ignored.txt"},
    ]
    assert agent_module.extract_citations(steps) == ["hr.txt", "remote.txt"]


def test_final_answer_skips_tool_call_messages():
    messages = [
        AIMessage(content="Final."),
        _tool_call("calculator", {"expression": "1"}, "c1"),
    ]
    assert agent_module.final_answer(messages) == "Final."


# ── Full graph run ─────────────────────────────────────────────────────────────

def _scripted_agent(responses: list[AIMessage]):
    return create_react_agent(
        model=ScriptedChatModel(responses=responses),
        tools=[calculator],
        state_modifier=agent_module.SYSTEM_PROMPT,
    )


@patch.object(agent_module, "_check_confidence", return_value=None)
def test_run_agent_executes_tool_and_returns_answer(_mock_conf):
    graph = _scripted_agent([
        _tool_call("calculator", {"expression": "2 + 3"}, "c1"),
        AIMessage(content="2 + 3 = 5"),
    ])
    with patch.object(agent_module, "get_agent", return_value=graph):
        result = agent_module.run_agent(
            "what is 2 + 3?",
            chat_history=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        )

    assert result["output"] == "2 + 3 = 5"
    assert result["intermediate_steps"] == [{"tool": "calculator", "input": "2 + 3", "output": "5"}]
    assert result["escalated"] is False


@patch.object(agent_module, "_check_confidence", return_value=None)
def test_run_agent_stops_at_iteration_limit(_mock_conf):
    # The model never stops calling tools
    graph = _scripted_agent([
        _tool_call("calculator", {"expression": f"{i} + 1"}, f"c{i}") for i in range(50)
    ])
    with patch.object(agent_module, "get_agent", return_value=graph):
        result = agent_module.run_agent("loop forever")

    assert result["output"] == agent_module.ITERATION_LIMIT_MESSAGE
