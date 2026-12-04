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
