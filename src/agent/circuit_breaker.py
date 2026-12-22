"""
Circuit breaker for Azure OpenAI calls.

States:
    CLOSED  → normal operation, requests pass through
    OPEN    → too many failures, requests rejected immediately
    HALF_OPEN → cooldown expired, allow one probe request to test recovery

Prevents cascading failures when Azure OpenAI returns 429/503 repeatedly.
Instead of retrying into a failing service, the circuit opens and fails fast.
"""
from __future__ import annotations

import threading
import time
from enum import Enum

from src.utils.logger import get_logger

logger = get_logger(__name__)


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpen(RuntimeError):
    """Raised when the circuit is open and requests are being rejected."""


class CircuitBreaker:
    """
    Thread-safe circuit breaker.

    Args:
        failure_threshold: consecutive failures before opening the circuit.
        recovery_timeout: seconds to wait before transitioning OPEN → HALF_OPEN.
        name: identifier for logging.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        name: str = "azure-openai",
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.name = name

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                elapsed = time.monotonic() - self._last_failure_time
                if elapsed >= self.recovery_timeout:
                    self._state = CircuitState.HALF_OPEN
                    logger.info(
                        f"Circuit '{self.name}' → HALF_OPEN (probing)",
                        extra={"elapsed_s": round(elapsed, 1)},
                    )
            return self._state

    def call(self, func, *args, **kwargs):
        """
        Execute func through the circuit breaker.
        Raises CircuitBreakerOpen if the circuit is open.
        """
        current_state = self.state

        if current_state == CircuitState.OPEN:
            raise CircuitBreakerOpen(
                f"Circuit '{self.name}' is OPEN — Azure OpenAI unavailable. "
                f"Retry after {self.recovery_timeout}s cooldown."
            )

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as exc:
            self._on_failure(exc)
            raise

    def _on_success(self) -> None:
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                logger.info(f"Circuit '{self.name}' → CLOSED (recovered)")
            self._failure_count = 0
            self._state = CircuitState.CLOSED

    def _on_failure(self, exc: Exception) -> None:
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.monotonic()

            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                logger.error(
                    f"Circuit '{self.name}' → OPEN (probe failed)",
                    extra={"error": str(exc)[:200]},
                )
            elif self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                logger.error(
                    f"Circuit '{self.name}' → OPEN after {self._failure_count} failures",
                    extra={"error": str(exc)[:200]},
                )

    def reset(self) -> None:
        """Manual reset — for admin endpoints or testing."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            logger.info(f"Circuit '{self.name}' manually reset → CLOSED")

    def get_status(self) -> dict:
        return {
            "name": self.name,
            "state": self.state,
            "failure_count": self._failure_count,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout_s": self.recovery_timeout,
        }


# ── Module-level singleton ────────────────────────────────────────────────────
openai_circuit = CircuitBreaker(
    failure_threshold=5,
    recovery_timeout=60.0,
    name="azure-openai",
)
