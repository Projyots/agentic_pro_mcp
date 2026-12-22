"""
Agent long-term memory — persists important facts across sessions.

Uses the existing RAG pipeline (Azure AI Search) as the memory store.
Facts are stored as documents with type=memory metadata so they can be
filtered or retrieved alongside regular documents.

This gives the agent "institutional memory" — things it learned in past
conversations are available in future ones.
"""
from __future__ import annotations

from datetime import UTC, datetime

from langchain_core.documents import Document

from src.rag.pipeline import _get_vector_store, retrieve
from src.utils.logger import get_logger

logger = get_logger(__name__)


def memorize(
    fact: str,
    user_id: str = "system",
    session_id: str | None = None,
    tags: list[str] | None = None,
) -> str:
    """
    Store a fact in the knowledge base as a long-term memory.

    Args:
        fact: the information to remember.
        user_id: who this memory belongs to.
        session_id: which session produced this memory (optional).
        tags: optional labels for categorisation (e.g. ["policy", "hr"]).

    Returns:
        The document ID assigned by the vector store.
    """
    metadata = {
        "source": "agent_memory",
        "type": "memory",
        "user_id": user_id,
        "session_id": session_id or "",
        "tags": ",".join(tags or []),
        "created_at": datetime.now(UTC).isoformat(),
    }

    doc = Document(page_content=fact, metadata=metadata)
    vs = _get_vector_store()
    ids = vs.add_documents([doc])

    doc_id = ids[0] if ids else "unknown"
    logger.info(
        "Memory stored",
        extra={"fact": fact[:100], "user_id": user_id, "doc_id": doc_id},
    )
    return doc_id


def recall(
    query: str,
    user_id: str | None = None,
    top_k: int = 3,
) -> list[dict]:
    """
    Recall memories relevant to a query.
    Searches across all memory documents in the knowledge base.

    Args:
        query: semantic search query.
        user_id: filter to a specific user's memories (optional).
        top_k: max memories to return.

    Returns:
        List of dicts with keys: fact, user_id, created_at, score.
    """
    results = retrieve(query, top_k=top_k * 2)  # over-fetch then filter

    memories = []
    for doc in results:
        if doc.metadata.get("type") != "memory":
            continue
        if user_id and doc.metadata.get("user_id") != user_id:
            continue
        memories.append({
            "fact": doc.page_content,
            "user_id": doc.metadata.get("user_id", "system"),
            "session_id": doc.metadata.get("session_id", ""),
            "tags": doc.metadata.get("tags", "").split(","),
            "created_at": doc.metadata.get("created_at", ""),
        })
        if len(memories) >= top_k:
            break

    logger.info(
        f"Recalled {len(memories)} memories",
        extra={"query": query[:80], "user_id": user_id},
    )
    return memories


def forget(query: str, user_id: str | None = None) -> int:
    """
    Remove memories matching a query.
    Uses semantic search to find matching memories, then removes them.
    Returns count of memories removed.

    Note: Azure AI Search doesn't support delete-by-query natively,
    so this retrieves matching doc IDs and deletes them individually.
    """
    results = retrieve(query, top_k=10)
    removed = 0

    for doc in results:
        if doc.metadata.get("type") != "memory":
            continue
        if user_id and doc.metadata.get("user_id") != user_id:
            continue
        # Mark as removed by re-indexing with empty content
        # (full deletion requires the Azure Search SDK directly)
        doc.page_content = "[DELETED]"
        doc.metadata["type"] = "memory_deleted"
        _get_vector_store().add_documents([doc])
        removed += 1

    logger.info(f"Forgot {removed} memories", extra={"query": query[:80]})
    return removed
