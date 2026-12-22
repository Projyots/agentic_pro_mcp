"""
Redis-backed session store for chat history.
Falls back to in-process dict when Redis is not configured (local dev without Redis).
"""
from __future__ import annotations

import json
from datetime import datetime

import redis

from src.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Singleton Redis client ─────────────────────────────────────────────────────
_redis_client: redis.Redis | None = None


def _get_redis() -> redis.Redis | None:
    global _redis_client
    if _redis_client is not None:
        return _redis_client

    s = get_settings()
    if not s.redis_url:
        return None

    try:
        client = redis.from_url(
            s.redis_url,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        client.ping()                          # fail fast if unreachable
        _redis_client = client
        logger.info("Redis session store connected")
    except Exception as e:
        logger.warning(f"Redis unavailable — falling back to in-process store: {e}")
        _redis_client = None

    return _redis_client


# ── In-process fallback ────────────────────────────────────────────────────────
_local_store: dict[str, dict] = {}


# ── Public API ─────────────────────────────────────────────────────────────────

def get_history(session_id: str) -> list[dict]:
    """Return chat history for the given session. Empty list if not found."""
    client = _get_redis()

    if client:
        raw = client.get(f"session:{session_id}:history")
        if raw:
            data: list[dict] = json.loads(str(raw))
            return data
        return []

    # Fallback: in-process
    return _local_store.get(session_id, {}).get("history", [])


def save_history(session_id: str, history: list[dict]) -> None:
    """Persist chat history. Refreshes TTL on every save."""
    s = get_settings()
    client = _get_redis()

    if client:
        client.setex(
            name=f"session:{session_id}:history",
            time=s.session_ttl_seconds,
            value=json.dumps(history),
        )
        # Touch metadata key so we can list/inspect sessions
        client.setex(
            name=f"session:{session_id}:meta",
            time=s.session_ttl_seconds,
            value=json.dumps({"last_active": datetime.utcnow().isoformat()}),
        )
        return

    # Fallback: in-process
    _local_store[session_id] = {
        "history": history,
        "last_active": datetime.utcnow().isoformat(),
    }


def delete_session(session_id: str) -> None:
    """Explicitly remove a session (e.g. user logout)."""
    client = _get_redis()
    if client:
        client.delete(f"session:{session_id}:history", f"session:{session_id}:meta")
        return
    _local_store.pop(session_id, None)


def append_turn(session_id: str, user_message: str, assistant_reply: str) -> list[dict]:
    """
    Load history, append the latest turn, save, and return the updated history.
    Keeps last session_max_history turns to avoid unbounded context growth.
    """
    s = get_settings()
    history = get_history(session_id)

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": assistant_reply})

    # Sliding window — keep only the most recent N turns
    if len(history) > s.session_max_history * 2:   # *2 because each turn = 2 messages
        history = history[-(s.session_max_history * 2):]

    save_history(session_id, history)
    return history
