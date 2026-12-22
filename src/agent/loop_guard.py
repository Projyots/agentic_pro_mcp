"""
Loop prevention: detects and blocks repeated identical tool calls within a single agent run.
"""
from __future__ import annotations

from collections import defaultdict

from src.utils.logger import get_logger

logger = get_logger(__name__)


class LoopGuard:
    """
    Tracks tool calls during a single agent run.
    Raises RuntimeError if the same (tool, input) pair is seen more than max_repeats times.
    """

    def __init__(self, max_repeats: int = 2):
        self.max_repeats = max_repeats
        self._counts: dict[str, int] = defaultdict(int)

    def check(self, tool: str, tool_input: str) -> None:
        """Call before each tool execution. Raises if a loop is detected."""
        key = f"{tool}:{tool_input}"
        self._counts[key] += 1
        if self._counts[key] > self.max_repeats:
            logger.warning(
                "Loop detected",
                extra={"tool": tool, "input": tool_input[:120], "count": self._counts[key]},
            )
            raise RuntimeError(
                f"Loop detected: tool '{tool}' called with identical input "
                f"{self._counts[key]} times. Try a different approach."
            )

    def reset(self) -> None:
        self._counts.clear()
