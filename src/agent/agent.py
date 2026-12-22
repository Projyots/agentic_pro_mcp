"""
LangGraph ReAct agent — wires the LLM, tools, and system guardrails together.

The agent is a compiled LangGraph graph (model node <-> tools node). Each run
returns the full message list; this module turns it back into the
`output / intermediate_steps / citations` shape the API and evaluator use.
"""
from __future__ import annotations

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_openai import AzureChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph.graph import CompiledGraph
from langgraph.prebuilt import create_react_agent

from src.agent.circuit_breaker import openai_circuit
from src.agent.loop_guard import LoopGuard
from src.agent.retry import with_retry
from src.agent.tools import ALL_TOOLS
from src.config import get_settings
from src.rag.pipeline import retrieve_with_scores
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Responsible-AI system prompt (guardrail) ──────────────────────────────────
SYSTEM_PROMPT = """You are an intelligent research assistant with access to internal \
documents and web search. You help users understand documents, answer questions, \
and perform calculations.

GUIDELINES — follow these at all times:
1. Be accurate: only state facts that are supported by the retrieved documents or \
   reliable sources. Cite your sources with [Source: <filename>] tags.
2. Be helpful: break down complex questions into clear steps using your tools.
3. Be safe: refuse requests for harmful, illegal, unethical, or privacy-violating content.
4. Be transparent: if you are uncertain, say so. Do not fabricate information.
5. Keep responses concise unless the user asks for detail.

When using tools, always think step-by-step:
- First, decide which tool is most appropriate.
- Execute the tool and read the output carefully.
- If the output is insufficient, try a different tool or rephrase the query.
- Synthesize a final answer with citations before responding.
"""

ITERATION_LIMIT_MESSAGE = (
    "I couldn't finish this request within the allowed number of tool steps. "
    "Please try a more specific question."
)


def _build_llm() -> AzureChatOpenAI:
    s = get_settings()
    common = dict(
        azure_endpoint=s.azure_openai_endpoint,
        azure_deployment=s.azure_openai_chat_deployment,
        api_version=s.azure_openai_api_version,
        temperature=0.1,
        streaming=False,
    )
    if s.azure_openai_api_key:
        return AzureChatOpenAI(api_key=s.azure_openai_api_key, **common)

    # No key configured: use Entra ID (managed identity / az login)
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
    )
    return AzureChatOpenAI(azure_ad_token_provider=token_provider, **common)


def build_agent() -> CompiledGraph:
    s = get_settings()
    return create_react_agent(
        model=_build_llm(),
        tools=ALL_TOOLS,
        state_modifier=SYSTEM_PROMPT,
        debug=s.agent_verbose,
    )


# Module-level singleton — initialized on first call
_agent: CompiledGraph | None = None


def get_agent() -> CompiledGraph:
    global _agent
    if _agent is None:
        logger.info("Initializing LangGraph agent")
        _agent = build_agent()
    return _agent


def _check_confidence(query: str) -> dict | None:
    """
    Run a pre-flight RAG confidence check.
    Returns an escalation dict if confidence is too low, otherwise None.
    """
    s = get_settings()
    try:
        docs_with_scores = retrieve_with_scores(query, top_k=1)
        score = docs_with_scores[0][1] if docs_with_scores else 0.0

        if score < s.hitl_confidence_threshold:
            logger.warning(
                "Low confidence — escalating to human",
                extra={"score": round(score, 3), "threshold": s.hitl_confidence_threshold},
            )
            return {
                "output": (
                    "I don't have enough reliable information to answer this confidently. "
                    "This query has been escalated for human review."
                ),
                "escalated": True,
                "confidence_score": round(score, 3),
                "intermediate_steps": [],
                "citations": [],
            }
    except Exception as e:
        logger.warning(f"Confidence check failed — proceeding anyway: {e}")
    return None


def extract_steps(messages: list[BaseMessage]) -> list[dict]:
    """
    Pair each tool call the model made with the tool's result.
    Returns [{"tool", "input", "output"}] in call order.
    """
    calls: dict[str, dict] = {}
    steps: list[dict] = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                calls[call["id"]] = call
        elif isinstance(msg, ToolMessage):
            call = calls.get(msg.tool_call_id, {})
            args = call.get("args", {})
            # Single-argument tools: report the bare value, like AgentExecutor did
            tool_input = next(iter(args.values())) if len(args) == 1 else args
            steps.append({
                "tool": call.get("name", msg.name or "unknown"),
                "input": tool_input,
                "output": str(msg.content),
            })
    return steps


def extract_citations(steps: list[dict]) -> list[str]:
    """Unique source filenames from rag_search results, in order of appearance."""
    citations: list[str] = []
    for step in steps:
        if step["tool"] != "rag_search":
            continue
        for line in step["output"].split("\n"):
            if line.startswith("[") and "Source:" in line:
                src = line.split("Source:")[-1].strip()
                if src and src not in citations:
                    citations.append(src)
    return citations


def final_answer(messages: list[BaseMessage]) -> str:
    """Content of the last AI message that isn't a tool call."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            return str(msg.content)
    return ""


@with_retry(max_attempts=3, base_delay=2.0, max_delay=30.0)
def run_agent(query: str, chat_history: list | None = None) -> dict:
    """
    Run the agent against a user query.
    Returns dict with keys: output, escalated, confidence_score,
    intermediate_steps, citations.

    Retries up to 3 times on transient Azure errors (429, 503, timeouts).
    Raises immediately on non-retryable errors (auth, bad input).
    """
    # ── Confidence gate — escalate before running if RAG score too low ────────
    escalation = _check_confidence(query)
    if escalation:
        return escalation

    s = get_settings()
    agent = get_agent()
    messages = [*(chat_history or []), {"role": "user", "content": query}]

    # Each tool round-trip is two graph steps (model -> tools), plus the final answer
    config = {"recursion_limit": 2 * s.agent_max_iterations + 1}

    try:
        result = openai_circuit.call(agent.invoke, {"messages": messages}, config)
    except GraphRecursionError:
        logger.warning("Agent hit iteration limit", extra={"query": query[:80]})
        return {
            "output": ITERATION_LIMIT_MESSAGE,
            "escalated": False,
            "confidence_score": None,
            "intermediate_steps": [],
            "citations": [],
        }

    steps = extract_steps(result["messages"])

    # ── Loop guard: scan tool calls for repeated identical calls ──────────────
    guard = LoopGuard(max_repeats=2)
    for step in steps:
        guard.check(step["tool"], str(step["input"]))

    citations = extract_citations(steps)

    logger.info("Agent completed", extra={"query": query[:80], "citations": citations})
    return {
        "output": final_answer(result["messages"]),
        "escalated": False,
        "confidence_score": None,
        "intermediate_steps": [{**step, "output": step["output"][:500]} for step in steps],
        "citations": citations,
    }
