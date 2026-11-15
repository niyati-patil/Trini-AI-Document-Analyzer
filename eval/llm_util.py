# eval/llm_util.py
# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers for every LLM call the harness makes:
#   - DiskCache: one JSON file per call, keyed by sha256 of (prompt, model, params).
#     Re-runs cost nothing and are reproducible, and a run interrupted by the daily
#     quota resumes where it stopped.
#   - Pacer: keeps each model under its requests-per-minute limit.
#   - classify_error: tells quota exhaustion (stop for today) from transient
#     server errors (retry with backoff).
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

from eval.corpus import REPO_ROOT

CACHE_DIR = REPO_ROOT / "eval" / "cache"

# Free tier, from the owner's AI Studio rate-limit page (2026-11-15): 5 RPM, 20 RPD.
RPM_LIMIT = 5
RPD_LIMIT = 20


class QuotaExhausted(Exception):
    """The provider says the quota is used up. Stop calling this model for now."""


def cache_key(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCache:
    def __init__(self, namespace: str):
        self.dir = CACHE_DIR / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        p = self._path(key)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def put(self, key: str, value: Dict[str, Any]) -> None:
        tmp = self._path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self._path(key))


class Pacer:
    """Minimum spacing between calls to one model (60 / RPM seconds, plus margin)."""

    def __init__(self, rpm: int = RPM_LIMIT, margin_s: float = 1.0):
        self.interval = 60.0 / rpm + margin_s
        self._last = 0.0

    def wait(self) -> None:
        delay = self._last + self.interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


def classify_error(err: Optional[str]) -> str:
    """'quota' | 'transient' | 'other' from an error message."""
    if not err:
        return "other"
    e = err.upper()
    if "429" in e or "RESOURCE_EXHAUSTED" in e or "QUOTA" in e:
        return "quota"
    if any(s in e for s in ("503", "504", "500", "UNAVAILABLE", "DEADLINE",
                            "TIMEOUT", "TIMED OUT", "INTERNAL")):
        return "transient"
    return "other"


def backoff_sleep(attempt: int, base_s: float = 20.0) -> float:
    """Exponential backoff with jitter: about 20 s, 40 s, 80 s, …"""
    s = base_s * (2 ** attempt) * (0.75 + 0.5 * random.random())
    time.sleep(s)
    return s
