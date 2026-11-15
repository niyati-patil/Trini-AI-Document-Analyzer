# eval/backends/base.py
# ──────────────────────────────────────────────────────────────────────────────
# The interface every stack (legacy, v2) implements. run_eval.py and metrics.py
# only ever talk to this interface.
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import Any, Dict, List, Protocol

# A chunk, as every backend must return it (pages 1-based, inclusive):
#   {"chunk_id": str, "doc_key": str, "page_start": int, "page_end": int,
#    "score": float | None, "text": str}
Chunk = Dict[str, Any]


class Backend(Protocol):
    name: str
    stage_names: List[str]          # in pipeline order, e.g. ["dense", "rerank", "mmr"]
    generation_model: str

    def validate(self, doc_keys: List[str]) -> None:
        """Raise if any doc_key has no indexed chunks. Called before a run."""

    def retrieve(self, question: str, doc_key: str) -> Dict[str, Any]:
        """
        {"stages": {stage_name: [Chunk, ...]},   ranked best-first
         "final": [Chunk, ...],                   what generation receives
         "timings_ms": {stage_name: float, ...}}
        """

    def generate(self, question: str, final: List[Chunk]) -> Dict[str, Any]:
        """
        {"answer": str, "context": str, "num_sources_supplied": int,
         "usage": {...} | None, "latency_ms": float | None, "finish_reason": str | None,
         "error": str | None, "fallback_used": bool, "cached": bool, "attempts": int}
        Raises llm_util.QuotaExhausted when the provider's daily quota is used up.
        """
