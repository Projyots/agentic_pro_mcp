"""
HITL approval gate — Pattern 1.

High-risk tool calls are intercepted and held pending human approval.
Approvals are stored in Redis (or in-process fallback) with a 24-hour TTL.

Flow:
    1. Agent calls request_approval(tool, args) before executing a risky action.
    2. A pending approval record is created and returned to the caller.
    3. A reviewer hits POST /api/v1/approvals/{approval_id}/approve or /reject.
    4. Agent polls get_approval_status() and proceeds or aborts.
"""
from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from enum import Enum

from src.agent.session import _get_redis
from src.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


# Tools that require human approval before execution
HIGH_RISK_TOOLS = {
    "ingest_documents",   # modifies the knowledge base
    "ingest_text",        # modifies the knowledge base
    "web_search",         # external network call — may be restricted in some banks
}

# In-process fallback (used when Redis is unavailable)
_local_approvals: dict[str, dict] = {}


def _key(approval_id: str) -> str:
    return f"approval:{approval_id}"


def request_approval(tool: str, tool_input: str, requested_by: str = "agent") -> dict:
    """
    Create a pending approval record. Returns the approval dict.
    The caller should surface the approval_id to the reviewer UI.
    """
    s = get_settings()
    approval_id = str(uuid.uuid4())
    record = {
        "approval_id": approval_id,
        "tool": tool,
        "tool_input": tool_input,
        "status": ApprovalStatus.PENDING,
        "requested_by": requested_by,
        "requested_at": datetime.now(UTC).isoformat(),
        "reviewed_at": None,
        "reviewer_note": None,
    }

    client = _get_redis()
    if client:
        client.setex(_key(approval_id), s.hitl_approval_ttl_seconds, json.dumps(record))
    else:
        _local_approvals[approval_id] = record

    logger.info(
        "Approval requested",
        extra={"approval_id": approval_id, "tool": tool},
    )
    return record


def get_approval(approval_id: str) -> dict | None:
    """Retrieve an approval record by ID. Returns None if not found or expired."""
    client = _get_redis()
    if client:
        raw = client.get(_key(approval_id))
        if not raw:
            return None
        return json.loads(str(raw))
    return _local_approvals.get(approval_id)


def set_approval_status(
    approval_id: str,
    status: ApprovalStatus,
    reviewer_note: str | None = None,
) -> dict | None:
    """Update the status of an approval record. Returns updated record or None if not found."""
    s = get_settings()
    record = get_approval(approval_id)
    if not record:
        return None

    record["status"] = status
    record["reviewed_at"] = datetime.now(UTC).isoformat()
    record["reviewer_note"] = reviewer_note

    client = _get_redis()
    if client:
        client.setex(_key(approval_id), s.hitl_approval_ttl_seconds, json.dumps(record))
    else:
        _local_approvals[approval_id] = record

    logger.info(
        "Approval updated",
        extra={"approval_id": approval_id, "status": status},
    )
    return record


def is_high_risk(tool: str) -> bool:
    return tool in HIGH_RISK_TOOLS
