"""
Agent tools:
  1. rag_search        — semantic search over indexed documents
  2. document_summarizer — summarize a block of text via Azure OpenAI
  3. calculator        — safe arithmetic evaluation
  4. web_search        — DuckDuckGo fallback (no API key required)
"""
from __future__ import annotations

import ast
import math
from typing import Any

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from langchain.tools import tool
from langchain_openai import AzureChatOpenAI

from src.agent.approvals import is_high_risk, request_approval
from src.config import get_settings
from src.rag.pipeline import ingest_text, retrieve
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_llm() -> AzureChatOpenAI:
    s = get_settings()
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
    )
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        azure_deployment=s.azure_openai_chat_deployment,
        azure_ad_token_provider=token_provider,
        api_version=s.azure_openai_api_version,
        temperature=0.0,
        max_tokens=1024,
    )


# ── Tool 1: RAG Search ────────────────────────────────────────────────────────

@tool
def rag_search(query: str) -> str:
    """
    Search the internal document knowledge base using semantic similarity.
    Use this tool when you need to answer questions about uploaded documents,
    policies, reports, or any indexed content.
    Input: a natural language query string.
    Output: relevant passages with source metadata.
    """
    try:
        docs = retrieve(query)
        if not docs:
            return "No relevant documents found for this query."

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "")
            loc = f"{source}" + (f" (page {page})" if page else "")
            results.append(f"[{i}] Source: {loc}\n{doc.page_content.strip()}")

        return "\n\n---\n\n".join(results)
    except Exception as e:
        logger.error(f"rag_search error: {e}")
        return f"Error during document search: {str(e)}"


# ── Tool 2: Document Summarizer ───────────────────────────────────────────────

@tool
def document_summarizer(text: str) -> str:
    """
    Summarize a long passage or document excerpt using Azure OpenAI.
    Use this tool when you have retrieved a document and need a concise summary.
    Input: the text to summarize.
    Output: a bullet-point summary.
    """
    if len(text) < 50:
        return "Text too short to summarize meaningfully."
    try:
        llm = _get_llm()
        prompt = (
            "You are a precise summarization assistant. "
            "Summarize the following text in 3-5 concise bullet points. "
            "Be factual and do not add information not present in the text.\n\n"
            f"TEXT:\n{text[:4000]}"  # guard against token overflow
        )
        response = llm.invoke(prompt)
        return str(response.content)
    except Exception as e:
        logger.error(f"document_summarizer error: {e}")
        return f"Error during summarization: {str(e)}"


# ── Tool 3: Calculator ────────────────────────────────────────────────────────

# Whitelist of safe AST node types for eval guard
_SAFE_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Num, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
    ast.FloorDiv, ast.USub, ast.UAdd, ast.Call, ast.Name,
    ast.Load,
)
_SAFE_NAMES = {
    "abs": abs, "round": round, "sqrt": math.sqrt,
    "log": math.log, "log10": math.log10, "pi": math.pi, "e": math.e,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "ceil": math.ceil, "floor": math.floor,
}


def _safe_eval(expr: str) -> Any:
    tree = ast.parse(expr.strip(), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _SAFE_NODES):
            raise ValueError(f"Unsafe node: {type(node).__name__}")
    return eval(compile(tree, "<string>", "eval"), {"__builtins__": {}}, _SAFE_NAMES)


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.
    Use this tool for any arithmetic, percentage, or algebraic calculation.
    Input: a math expression string e.g. '(15 * 8) / 100' or 'sqrt(144)'.
    Output: the numeric result as a string.
    """
    try:
        result = _safe_eval(expression)
        return str(result)
    except Exception as e:
        return f"Calculation error: {str(e)}"


# ── Tool 4: Web Search (DuckDuckGo — no API key needed) ──────────────────────

def _approval_message(tool_name: str, tool_input: str) -> str:
    """Create a standard approval-required message returned to the agent."""
    approval = request_approval(tool_name, tool_input[:200], requested_by="agent")
    approval_id = approval["approval_id"]
    return (
        f"[APPROVAL REQUIRED] '{tool_name}' is restricted and requires human approval "
        f"before execution. Approval ID: {approval_id}. "
        f"Inform the user that a reviewer must approve at: "
        f"POST /api/v1/approvals/{approval_id}/approve"
    )


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information not present in internal documents.
    Use this tool for recent events, general knowledge, or external data.
    Input: a search query string.
    Output: top search result snippets.
    NOTE: This tool requires human approval — it will return an approval ID if restricted.
    """
    if is_high_risk("web_search"):
        logger.warning("web_search blocked — approval required", extra={"query": query[:80]})
        return _approval_message("web_search", query)

    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No web results found."
        output = []
        for r in results:
            title = r.get("title", "")
            body = r.get("body", "")
            url = r.get("href", "")
            output.append(f"**{title}**\n{body}\nURL: {url}")
        return "\n\n---\n\n".join(output)
    except ImportError:
        return "Web search unavailable — duckduckgo_search package not installed."
    except Exception as e:
        logger.error(f"web_search error: {e}")
        return f"Web search failed: {str(e)}"


# ── Tool 5: Index Content ─────────────────────────────────────────────────────

@tool
def index_content(text: str) -> str:
    """
    Index raw text into the Azure AI Search knowledge base.
    Use this tool when the user explicitly asks to save or index information.
    Input: the text content to index.
    Output: confirmation of indexing or an approval ID if approval is required.
    NOTE: This tool requires human approval — it will return an approval ID if restricted.
    """
    if is_high_risk("ingest_text"):
        logger.warning("index_content blocked — approval required")
        return _approval_message("ingest_text", text[:200])

    try:
        chunks = ingest_text(text, metadata={"source": "agent-upload"})
        return f"Successfully indexed {chunks} chunks into the knowledge base."
    except Exception as e:
        logger.error(f"index_content error: {e}")
        return f"Indexing failed: {str(e)}"


# ── Export all tools ──────────────────────────────────────────────────────────

ALL_TOOLS = [rag_search, document_summarizer, calculator, web_search, index_content]
