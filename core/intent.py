"""Small pure helpers for recognising summary requests and sampling a document."""
from __future__ import annotations

import re
from typing import Any, List

_SUMMARY_RE = re.compile(
    r"\bsummar(?:y|ies|ize|ise|izing|ising)\b"
    r"|\boverview\b"
    r"|\btl;?\s?dr\b"
    r"|\bwhat(?:'s|\s+is)\s+(?:this|the|that)\s+(?:document|doc|pdf|file|paper|report|article|text)\s+(?:about|on)\b"
    r"|\bwhat(?:'s|\s+is)\s+(?:this|it)\s+about\b"
    r"|\b(?:main|key)\s+(?:points?|ideas?|takeaways?)\b"
    r"|\btakeaways?\b"
    r"|\bgist\b",
    re.IGNORECASE,
)


def is_summary_request(q: str) -> bool:
    """True if the question asks for a summary/overview of the whole document."""
    return bool(q and _SUMMARY_RE.search(q))


def spread_sample(chunks: List[Any], k: int = 12) -> List[Any]:
    """Pick k items evenly spaced across the list, in order, always including
    the first and last. Returns everything if len(chunks) <= k."""
    n = len(chunks)
    if n <= k:
        return list(chunks)
    if k <= 1:
        return [chunks[0]]
    idx = [round(i * (n - 1) / (k - 1)) for i in range(k)]
    return [chunks[i] for i in sorted(set(idx))]


_FOLLOWUP_RE = re.compile(
    r"\b(?:it|its|this|that|they|them|these|those|more|detail|details|example|examples"
    r"|elaborate|further|why|how so)\b"
    r"|\bexplain\s+further\b",
    re.IGNORECASE,
)


def is_followup(q: str) -> bool:
    """True for short questions or ones with referring words (it, this, more, example...)."""
    q = (q or "").strip()
    if not q:
        return False
    return len(q.split()) <= 8 or bool(_FOLLOWUP_RE.search(q))


def build_retrieval_query(q: str, history) -> str:
    """For a follow-up, prepend the most recent earlier user question that was not
    itself a follow-up, so chains like "another example" resolve to the original topic.
    history is a list of (role, text) tuples, oldest first, not including q itself."""
    if is_followup(q):
        users = [(t or "").strip() for r, t in (history or []) if r == "user" and (t or "").strip()]
        for text in reversed(users):
            if not is_followup(text):
                return f"{text} {q}"
        if users:
            return f"{users[0]} {q}"
    return q
