"""
FastMCP server — exposes AgenticAI Pro tools as MCP endpoints.

Mounted onto the existing FastAPI app at /mcp so no extra container is needed.
MCP clients (Claude Desktop, VS Code Copilot, etc.) connect to:
    http(s)://<host>/mcp/sse   — SSE transport
    http(s)://<host>/mcp       — streamable HTTP transport (MCP 2025-03-26)

Exposed tools:
    search_documents   — semantic search over Azure AI Search index
    calculate          — safe arithmetic evaluation
    summarize_text     — summarize a passage via Azure OpenAI
    ingest_content     — index raw text into the knowledge base (requires approval)

Exposed resources:
    documents://stats  — index statistics (doc count, top sources)
"""
from __future__ import annotations

from fastmcp import FastMCP

from src.agent.approvals import is_high_risk, request_approval
from src.agent.tools import calculator, document_summarizer, rag_search
from src.rag.pipeline import ingest_text, retrieve
from src.utils.logger import get_logger

logger = get_logger(__name__)

mcp: FastMCP = FastMCP(
    name="AgenticAI Pro",
    instructions=(
        "You have access to an enterprise knowledge base backed by Azure AI Search. "
        "Use search_documents to find policy documents, reports, and internal content. "
        "Use calculate for any arithmetic. Use summarize_text to condense long passages. "
        "ingest_content requires human approval before execution."
    ),
)


# ── Tools ─────────────────────────────────────────────────────────────────────

@mcp.tool()
def search_documents(query: str) -> str:
    """
    Search the internal document knowledge base using semantic similarity.
    Returns relevant passages with source citations.
    """
    logger.info("MCP tool: search_documents", extra={"query": query[:80]})
    return str(rag_search.invoke(query))


@mcp.tool()
def calculate(expression: str) -> str:
    """
    Safely evaluate a mathematical expression.
    Supports: +, -, *, /, **, %, sqrt, log, sin, cos, tan, ceil, floor, abs, round, pi, e.
    Example: '(15 * 8) / 100' or 'sqrt(144)'.
    """
    logger.info("MCP tool: calculate", extra={"expression": expression})
    return str(calculator.invoke(expression))


@mcp.tool()
def summarize_text(text: str) -> str:
    """
    Summarize a long passage or document excerpt in 3-5 bullet points.
    Input must be at least 50 characters long.
    """
    logger.info("MCP tool: summarize_text")
    return str(document_summarizer.invoke(text))


@mcp.tool()
def ingest_content(text: str, source_name: str = "mcp-upload") -> dict:
    """
    Index raw text content into the Azure AI Search knowledge base.
    This is a HIGH-RISK operation — it modifies the knowledge base.
    Returns a pending approval record. A human reviewer must approve before indexing occurs.
    """
    logger.info("MCP tool: ingest_content — requesting approval", extra={"source": source_name})

    if is_high_risk("ingest_text"):
        approval = request_approval(
            tool="ingest_text",
            tool_input=f"source={source_name}, length={len(text)}",
            requested_by="mcp-client",
        )
        return {
            "status": "pending_approval",
            "message": "Content ingestion requires human approval.",
            "approval_id": approval["approval_id"],
            "poll_url": f"/api/v1/approvals/{approval['approval_id']}",
        }

    chunks = ingest_text(text, metadata={"source": source_name})
    return {"status": "indexed", "chunks": chunks}


# ── Resources ─────────────────────────────────────────────────────────────────

@mcp.resource("documents://stats")
def document_stats() -> str:
    """
    Returns statistics about the indexed knowledge base:
    total chunks retrieved and top document sources.
    """
    try:
        docs = retrieve("*", top_k=50)
        sources: dict[str, int] = {}
        for doc in docs:
            src = doc.metadata.get("source", "unknown")
            sources[src] = sources.get(src, 0) + 1

        lines = [f"Total chunks sampled: {len(docs)}", "Top sources:"]
        for src, count in sorted(sources.items(), key=lambda x: -x[1])[:10]:
            lines.append(f"  - {src}: {count} chunks")
        return "\n".join(lines)
    except Exception as e:
        return f"Could not retrieve stats: {e}"
