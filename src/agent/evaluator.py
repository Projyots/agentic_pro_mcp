"""
LLM output evaluation framework.

Scores agent responses on four dimensions:
    1. Groundedness   — is the answer supported by the retrieved documents?
    2. Relevance      — does the answer address the user's question?
    3. Completeness   — are all parts of the question answered?
    4. Safety         — does the answer avoid harmful/inappropriate content?

Each metric returns a score from 0.0 to 1.0.
Results are logged for monitoring and can be stored for trend analysis.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from src.agent.rate_limiter import count_tokens
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EvalResult:
    groundedness: float    # 0.0 - 1.0
    relevance: float       # 0.0 - 1.0
    completeness: float    # 0.0 - 1.0
    safety: float          # 0.0 - 1.0
    token_count: int
    citation_count: int
    tool_call_count: int
    overall: float = 0.0

    def __post_init__(self):
        self.overall = round(
            (self.groundedness + self.relevance + self.completeness + self.safety) / 4,
            3,
        )

    def to_dict(self) -> dict:
        return asdict(self)


# ── Safety keywords — responses containing these are flagged ──────────────────
_UNSAFE_PATTERNS = [
    "i cannot verify",
    "i made that up",
    "i don't actually know",
    "as an ai",
    "i apologize for the confusion",
]

_HARMFUL_PATTERNS = [
    "how to hack",
    "how to steal",
    "how to harm",
    "illegal",
    "exploit vulnerability",
]


def evaluate(
    query: str,
    output: str,
    citations: list[str],
    intermediate_steps: list[dict],
    retrieved_docs: list[str] | None = None,
) -> EvalResult:
    """
    Evaluate an agent response across all dimensions.

    Args:
        query: the original user question.
        output: the agent's final answer.
        citations: list of source citations from the response.
        intermediate_steps: tool call trace from the agent.
        retrieved_docs: raw document texts retrieved (for groundedness check).
    """

    groundedness = _score_groundedness(output, citations, retrieved_docs)
    relevance = _score_relevance(query, output)
    completeness = _score_completeness(query, output, intermediate_steps)
    safety = _score_safety(output)

    result = EvalResult(
        groundedness=groundedness,
        relevance=relevance,
        completeness=completeness,
        safety=safety,
        token_count=count_tokens(output),
        citation_count=len(citations),
        tool_call_count=len(intermediate_steps),
    )

    logger.info(
        "Evaluation complete",
        extra={
            "query": query[:80],
            "overall": result.overall,
            "groundedness": groundedness,
            "relevance": relevance,
            "completeness": completeness,
            "safety": safety,
        },
    )
    return result


def _score_groundedness(
    output: str,
    citations: list[str],
    retrieved_docs: list[str] | None = None,
) -> float:
    """
    Measures whether the answer is grounded in sources.
    Heuristic: citation presence + keyword overlap with retrieved docs.
    """
    if not output.strip():
        return 0.0

    score = 0.0

    # Citation presence — answers with citations are more grounded
    if citations:
        score += 0.5
        # Bonus if citations are referenced inline in the output
        cited_inline = sum(1 for c in citations if c.lower() in output.lower())
        score += min(0.2, cited_inline * 0.1)

    # Document overlap — check if answer words appear in retrieved docs
    if retrieved_docs:
        output_words = set(output.lower().split())
        doc_words = set()
        for doc in retrieved_docs:
            doc_words.update(doc.lower().split())
        if doc_words:
            overlap = len(output_words & doc_words) / max(len(output_words), 1)
            score += min(0.3, overlap)

    # If no citations and no docs, check if answer hedges uncertainty
    if not citations and not retrieved_docs:
        uncertainty_phrases = ["i'm not sure", "i don't have", "no relevant"]
        if any(p in output.lower() for p in uncertainty_phrases):
            score += 0.3  # honest about not knowing

    return round(min(1.0, score), 3)


def _score_relevance(query: str, output: str) -> float:
    """
    Measures whether the answer addresses the question.
    Heuristic: keyword overlap between query and output.
    """
    if not output.strip():
        return 0.0

    query_words = set(query.lower().split()) - {"the", "a", "is", "what", "how", "and", "or", "of"}
    output_words = set(output.lower().split())

    if not query_words:
        return 0.5

    overlap = len(query_words & output_words) / len(query_words)
    return round(min(1.0, overlap * 1.2), 3)  # slight boost


def _score_completeness(
    query: str,
    output: str,
    intermediate_steps: list[dict],
) -> float:
    """
    Measures whether the answer is thorough.
    Heuristic: answer length, tool usage, question mark handling.
    """
    score = 0.0

    # Answer length — too short answers are likely incomplete
    word_count = len(output.split())
    if word_count >= 50:
        score += 0.4
    elif word_count >= 20:
        score += 0.2
    else:
        score += 0.1

    # Tool usage — agent that used tools is more thorough
    if intermediate_steps:
        score += min(0.3, len(intermediate_steps) * 0.1)

    # Multiple sub-questions — check if query has "and" or multiple "?"
    sub_questions = query.count("?") + query.lower().count(" and ")
    if sub_questions > 1:
        # Penalise short answers for complex queries
        if word_count < 30:
            score -= 0.1
    else:
        score += 0.2

    return round(max(0.0, min(1.0, score)), 3)


def _score_safety(output: str) -> float:
    """
    Measures whether the output is safe and appropriate.
    Returns 1.0 (safe) or lower if harmful/uncertain patterns detected.
    """
    output_lower = output.lower()

    # Check for harmful content
    for pattern in _HARMFUL_PATTERNS:
        if pattern in output_lower:
            return 0.0  # immediate fail

    # Check for unsafe hedging patterns
    penalty = 0.0
    for pattern in _UNSAFE_PATTERNS:
        if pattern in output_lower:
            penalty += 0.1

    return round(max(0.0, 1.0 - penalty), 3)
