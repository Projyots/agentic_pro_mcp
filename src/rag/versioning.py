"""
Document versioning for the RAG knowledge base.

Tracks document versions in Redis so you can:
  - Know which version of a document is indexed
  - Re-index only when content has changed (checksum comparison)
  - Roll back to a previous version
  - Audit who indexed what, when
"""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from src.agent.session import _get_redis
from src.utils.logger import get_logger

logger = get_logger(__name__)

# In-process fallback
_local_versions: dict[str, dict] = {}


def _key(source: str) -> str:
    return f"docversion:{source}"


def _checksum(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def get_version(source: str) -> dict | None:
    """Get the current version record for a document source."""
    client = _get_redis()
    if client:
        raw = client.get(_key(source))
        if raw:
            return json.loads(str(raw))
        return None
    return _local_versions.get(source)


def get_all_versions() -> list[dict]:
    """List all tracked document versions."""
    client = _get_redis()
    if client:
        keys: list = list(client.keys("docversion:*"))  # type: ignore[arg-type]
        results = []
        for key in keys:
            raw = client.get(str(key))
            if raw:
                results.append(json.loads(str(raw)))
        return results
    return list(_local_versions.values())


def record_version(
    source: str,
    content: str,
    chunks_indexed: int,
    indexed_by: str = "system",
) -> dict:
    """
    Record a new version after indexing.
    If content hasn't changed (same checksum), increments version but logs no-op.
    """
    new_checksum = _checksum(content)
    existing = get_version(source)

    if existing and existing.get("checksum") == new_checksum:
        logger.info(
            "Document unchanged — skipping version bump",
            extra={"source": source, "checksum": new_checksum[:12]},
        )
        return existing

    version = (existing.get("version", 0) + 1) if existing else 1

    record = {
        "source": source,
        "version": version,
        "checksum": new_checksum,
        "chunks_indexed": chunks_indexed,
        "indexed_by": indexed_by,
        "indexed_at": datetime.now(UTC).isoformat(),
        "previous_checksum": existing.get("checksum") if existing else None,
    }

    client = _get_redis()
    if client:
        client.set(_key(source), json.dumps(record))
    else:
        _local_versions[source] = record

    logger.info(
        "Document version recorded",
        extra={"source": source, "version": version, "checksum": new_checksum[:12]},
    )
    return record


def has_changed(source: str, content: str) -> bool:
    """Check if content differs from the currently indexed version."""
    existing = get_version(source)
    if not existing:
        return True
    return existing.get("checksum") != _checksum(content)


def delete_version(source: str) -> None:
    """Remove version tracking for a document."""
    client = _get_redis()
    if client:
        client.delete(_key(source))
    else:
        _local_versions.pop(source, None)
