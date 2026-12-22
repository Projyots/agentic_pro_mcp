"""
FastAPI route handlers.
"""
from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.agent.agent import run_agent
from src.agent.approvals import (
    ApprovalStatus,
    get_approval,
    is_high_risk,
    request_approval,
    set_approval_status,
)
from src.agent.circuit_breaker import openai_circuit
from src.agent.evaluator import evaluate
from src.agent.rate_limiter import count_tokens, estimate_chat_tokens, get_rate_limiter
from src.agent.session import append_turn, delete_session, get_history
from src.config import get_settings
from src.rag.pipeline import ingest_documents, ingest_text
from src.rag.versioning import get_all_versions, get_version
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


# ── Schemas ────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000, description="User message")
    session_id: str | None = Field(default=None, description="Session ID for multi-turn memory")
    chat_history: list[dict] | None = Field(
        default=None, description="Explicit history (overrides session)"
    )


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    intermediate_steps: list[dict]
    session_id: str | None = None
    escalated: bool = False
    confidence_score: float | None = None
    evaluation: dict | None = None
    tokens_used: int | None = None


class ApprovalRequest(BaseModel):
    tool: str = Field(..., description="Tool name requiring approval")
    tool_input: str = Field(..., description="Serialized tool input")
    requested_by: str = Field(default="agent", description="Who is requesting approval")


class ApprovalDecision(BaseModel):
    reviewer_note: str | None = Field(default=None, description="Optional reviewer comment")


class IngestResponse(BaseModel):
    chunks_indexed: int
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    return HealthResponse(status="ok")


@router.post("/chat", response_model=ChatResponse, tags=["Agent"])
async def chat(request: ChatRequest):
    """
    Send a message to the Agentic AI and receive a synthesized answer
    with source citations and the tool-call trace.

    Pass session_id to enable multi-turn memory via Redis.
    Omit session_id for stateless single-turn requests.
    """
    logger.info("POST /chat", extra={"user_msg": request.message[:80], "session": request.session_id})

    # ── Rate limit check (token-based) ────────────────────────────────────────
    rate_key = request.session_id or "anonymous"
    if request.chat_history is not None:
        history = request.chat_history
    elif request.session_id:
        history = get_history(request.session_id)
    else:
        history = []

    estimated = estimate_chat_tokens(request.message, history)
    limiter = get_rate_limiter()
    check = limiter.check(rate_key, estimated)
    if not check["allowed"]:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Token rate limit exceeded. "
                f"Used {check['current_usage']}/{check['limit']} tokens this hour. "
                f"Try again later."
            ),
        )

    try:
        result = run_agent(query=request.message, chat_history=history)

        # Record actual output tokens
        output_tokens = count_tokens(result["output"])
        limiter.record(rate_key, estimated + output_tokens)

        # Persist the new turn back to Redis if session is active
        if request.session_id:
            append_turn(request.session_id, request.message, result["output"])

        # ── Evaluate response quality ─────────────────────────────────────────
        eval_result = evaluate(
            query=request.message,
            output=result["output"],
            citations=result["citations"],
            intermediate_steps=result["intermediate_steps"],
        )

        return ChatResponse(
            answer=result["output"],
            citations=result["citations"],
            intermediate_steps=result["intermediate_steps"],
            session_id=request.session_id,
            escalated=result.get("escalated", False),
            confidence_score=result.get("confidence_score"),
            evaluation=eval_result.to_dict(),
            tokens_used=estimated + output_tokens,
        )
    except Exception as e:
        logger.error(f"Agent error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent execution failed: {str(e)}",
        ) from e


@router.delete("/session/{session_id}", tags=["Agent"])
async def clear_session(session_id: str):
    """Delete a session and its chat history from Redis."""
    delete_session(session_id)
    logger.info("Session cleared", extra={"session_id": session_id})
    return {"status": "ok", "session_id": session_id}


@router.post("/ingest", response_model=IngestResponse, tags=["RAG"])
async def ingest(file: UploadFile = File(...)):
    """
    Upload a .txt or .pdf document and index it into Azure AI Search.
    """
    logger.info("POST /ingest", extra={"file_name": file.filename})

    allowed_types = {"text/plain", "application/pdf"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type: {file.content_type}. Allowed: txt, pdf",
        )

    # ── Approval gate — ingest modifies the knowledge base ────────────────────
    if is_high_risk("ingest_text") and get_settings().app_env != "production":
        approval = request_approval(
            tool="ingest_text",
            tool_input=file.filename or "unknown",
            requested_by="api-user",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "status": "pending_approval",
                "message": "Document ingestion requires human approval.",
                "approval_id": approval["approval_id"],
                "poll_url": f"/api/v1/approvals/{approval['approval_id']}",
            },
        )

    try:
        content = await file.read()

        if file.content_type == "text/plain":
            text = content.decode("utf-8")
            chunks = ingest_text(text, metadata={"source": file.filename or "upload"})
        else:
            # PDF — write to temp file for PyPDFLoader
            import os
            import tempfile
            suffix = ".pdf"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            try:
                chunks = ingest_documents(tmp_path)
            finally:
                os.unlink(tmp_path)

        return IngestResponse(
            chunks_indexed=chunks,
            message=f"Successfully indexed {chunks} chunks from '{file.filename}'",
        )
    except Exception as e:
        logger.error(f"Ingest error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}",
        ) from e


# ── HITL Approval endpoints ────────────────────────────────────────────────────

@router.post("/approvals", tags=["HITL"], status_code=status.HTTP_201_CREATED)
async def create_approval(body: ApprovalRequest):
    """Request human approval for a high-risk tool call."""
    record = request_approval(
        tool=body.tool,
        tool_input=body.tool_input,
        requested_by=body.requested_by,
    )
    logger.info("Approval created", extra={"approval_id": record["approval_id"]})
    return record


@router.get("/approvals/{approval_id}", tags=["HITL"])
async def get_approval_status(approval_id: str):
    """Poll the status of a pending approval."""
    record = get_approval(approval_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Approval '{approval_id}' not found or expired.",
        )
    return record


@router.post("/approvals/{approval_id}/approve", tags=["HITL"])
async def approve(approval_id: str, body: ApprovalDecision):
    """Reviewer approves the pending tool call."""
    record = set_approval_status(
        approval_id, ApprovalStatus.APPROVED, body.reviewer_note
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Approval not found.")
    logger.info("Approval approved", extra={"approval_id": approval_id})
    return record


@router.post("/approvals/{approval_id}/reject", tags=["HITL"])
async def reject(approval_id: str, body: ApprovalDecision):
    """Reviewer rejects the pending tool call."""
    record = set_approval_status(
        approval_id, ApprovalStatus.REJECTED, body.reviewer_note
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Approval not found.")
    logger.info("Approval rejected", extra={"approval_id": approval_id})
    return record


# ── Circuit breaker status ─────────────────────────────────────────────────────

@router.get("/circuit-breaker", tags=["System"])
async def circuit_breaker_status():
    """Get the current state of the Azure OpenAI circuit breaker."""
    return openai_circuit.get_status()


@router.post("/circuit-breaker/reset", tags=["System"])
async def circuit_breaker_reset():
    """Manually reset the circuit breaker to CLOSED state."""
    openai_circuit.reset()
    return openai_circuit.get_status()


# ── Document versioning ────────────────────────────────────────────────────────

@router.get("/documents/versions", tags=["RAG"])
async def list_document_versions():
    """List all tracked document versions in the knowledge base."""
    return get_all_versions()


@router.get("/documents/versions/{source}", tags=["RAG"])
async def get_document_version(source: str):
    """Get version info for a specific document source."""
    version = get_version(source)
    if not version:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No version info for '{source}'.",
        )
    return version


# ── Agent memory ───────────────────────────────────────────────────────────────

class MemorizeRequest(BaseModel):
    fact: str = Field(..., min_length=5, description="The fact to remember")
    user_id: str = Field(default="system")
    tags: list[str] = Field(default_factory=list)


class RecallRequest(BaseModel):
    query: str = Field(..., min_length=1)
    user_id: str | None = None
    top_k: int = Field(default=3, ge=1, le=20)


@router.post("/memory/memorize", tags=["Memory"])
async def memorize_fact(body: MemorizeRequest):
    """Store a fact in the agent's long-term memory."""
    from src.agent.memory import memorize
    doc_id = memorize(fact=body.fact, user_id=body.user_id, tags=body.tags)
    return {"status": "stored", "doc_id": doc_id, "fact": body.fact}


@router.post("/memory/recall", tags=["Memory"])
async def recall_facts(body: RecallRequest):
    """Recall memories relevant to a query."""
    from src.agent.memory import recall
    memories = recall(query=body.query, user_id=body.user_id, top_k=body.top_k)
    return {"count": len(memories), "memories": memories}


# ── Rate limit status ──────────────────────────────────────────────────────────

@router.get("/rate-limit/{key}", tags=["System"])
async def rate_limit_status(key: str):
    """Check token usage for a session/user key."""
    rl = get_rate_limiter()
    usage = rl.get_usage(key)
    s = get_settings()
    return {
        "key": key,
        "tokens_used": usage,
        "limit": s.rate_limit_tokens_per_hour,
        "remaining": max(0, s.rate_limit_tokens_per_hour - usage),
    }
