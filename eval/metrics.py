# eval/metrics.py
# ──────────────────────────────────────────────────────────────────────────────
# Pure metric functions. No I/O and no network, and nothing here knows which
# backend (legacy or v2) produced the results.
#
# A retrieved chunk is a dict with at least:
#   {"doc_key": str, "page_start": int, "page_end": int}   (1-based, inclusive)
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import math
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

HIT_KS = (1, 3, 5, 10)
MRR_K = 10


# ── Relevance ─────────────────────────────────────────────────────────────────
def is_relevant(chunk: Dict[str, Any], doc_key: str, gold_pages: Iterable[int]) -> bool:
    """True if the chunk is from the right document and covers any gold page."""
    if chunk.get("doc_key") != doc_key:
        return False
    gold = set(gold_pages)
    return any(p in gold for p in range(int(chunk["page_start"]), int(chunk["page_end"]) + 1))


def first_relevant_rank(ranked: Sequence[Dict[str, Any]], doc_key: str,
                        gold_pages: Iterable[int]) -> Optional[int]:
    """1-based rank of the first relevant chunk, or None if there is none."""
    gold = list(gold_pages)
    for rank, chunk in enumerate(ranked, start=1):
        if is_relevant(chunk, doc_key, gold):
            return rank
    return None


def hit_at_k(rank: Optional[int], k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(rank: Optional[int], k: int = MRR_K) -> float:
    return 1.0 / rank if rank is not None and rank <= k else 0.0


def retrieval_metrics(per_question: List[Dict[str, Any]], stage: str) -> Dict[str, Any]:
    """
    per_question: [{"doc_key", "gold_pages", "stages": {stage: [chunks]}}], answerable only.
    Hit@k is reported only when k is at most the stage's depth; a 5-item stage
    cannot be scored at k=10, so that is reported as None (not available).
    """
    n = len(per_question)
    if n == 0:
        return {"n": 0}
    depth = max(len(q["stages"][stage]) for q in per_question)
    ranks = [first_relevant_rank(q["stages"][stage], q["doc_key"], q["gold_pages"])
             for q in per_question]
    out: Dict[str, Any] = {"n": n, "depth": depth}
    for k in HIT_KS:
        out[f"hit@{k}"] = (sum(hit_at_k(r, k) for r in ranks) / n) if k <= depth else None
    out[f"mrr@{MRR_K}"] = sum(reciprocal_rank(r) for r in ranks) / n
    out["ranks"] = ranks
    return out


# ── Negative control ──────────────────────────────────────────────────────────
def derange_within_doc(per_question: List[Dict[str, Any]], seed: int = 0) -> List[Dict[str, Any]]:
    """
    Negative control: give each question the retrieval results of a *different*
    question about the same document. A working harness must show a sharp MRR drop.
    Documents with only one question keep their results (no derangement possible);
    the count of those is returned under "_not_deranged".
    """
    rng = random.Random(seed)
    by_doc: Dict[str, List[int]] = {}
    for i, q in enumerate(per_question):
        by_doc.setdefault(q["doc_key"], []).append(i)
    out = [dict(q) for q in per_question]
    not_deranged = 0
    for idxs in by_doc.values():
        if len(idxs) < 2:
            not_deranged += len(idxs)
            continue
        perm = idxs[:]
        while any(a == b for a, b in zip(idxs, perm)):
            rng.shuffle(perm)
        for dst, src in zip(idxs, perm):
            out[dst] = {**per_question[dst], "stages": per_question[src]["stages"]}
    for q in out:
        q["_not_deranged"] = not_deranged
    return out


# ── Citations ─────────────────────────────────────────────────────────────────
_CITE_GROUP = re.compile(r"\[(\s*\d+\s*(?:[,\-–]\s*\d+\s*)*)\]")


def extract_citations(answer: str) -> List[int]:
    """All citation numbers in order: '[1][3]', '[1, 2]' and '[2-4]' are all understood."""
    nums: List[int] = []
    for m in _CITE_GROUP.finditer(answer or ""):
        for part in m.group(1).split(","):
            part = part.strip()
            rng = re.split(r"\s*[\-–]\s*", part)
            if len(rng) == 2 and rng[0].isdigit() and rng[1].isdigit():
                a, b = int(rng[0]), int(rng[1])
                nums.extend(range(a, b + 1) if a <= b else [a, b])
            elif part.isdigit():
                nums.append(int(part))
    return nums


def citation_check(answer: str, num_sources_supplied: int) -> Dict[str, Any]:
    """A citation is valid only if 1 ≤ n ≤ number of sources actually supplied."""
    cites = extract_citations(answer)
    invented = [n for n in cites if not 1 <= n <= num_sources_supplied]
    return {
        "citations": cites,
        "invented": invented,
        "has_citations": bool(cites),
        "all_valid": not invented,
    }


def citation_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """records: [{"answer", "num_sources_supplied"}]."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    checks = [citation_check(r["answer"], r["num_sources_supplied"]) for r in records]
    return {
        "n": n,
        "share_all_valid": sum(c["all_valid"] for c in checks) / n,
        "invented_citation_count": sum(len(c["invented"]) for c in checks),
        "answers_with_invented": sum(1 for c in checks if c["invented"]),
        "answers_without_citations": sum(1 for c in checks if not c["has_citations"]),
    }


# ── Groundedness (from judge verdicts) ────────────────────────────────────────
def groundedness_metrics(verdicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """verdicts: [{"claims": [{"supported": bool}, ...]}] for answered questions."""
    n = len(verdicts)
    if n == 0:
        return {"n": 0}
    claims = [c for v in verdicts for c in v.get("claims", [])]
    supported = sum(1 for c in claims if c.get("supported"))
    fully = sum(1 for v in verdicts
                if v.get("claims") and all(c.get("supported") for c in v["claims"]))
    no_claims = sum(1 for v in verdicts if not v.get("claims"))
    return {
        "n": n,
        "claims": len(claims),
        "share_claims_supported": (supported / len(claims)) if claims else None,
        "share_fully_grounded": fully / n,
        "answers_with_no_claims": no_claims,
    }


# ── Refusal pair ──────────────────────────────────────────────────────────────
def refusal_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """records: [{"answerable": bool, "refused": bool}]. Always reported as a pair."""
    unans = [r for r in records if not r["answerable"]]
    ans = [r for r in records if r["answerable"]]
    return {
        "correct_refusal_rate": (sum(r["refused"] for r in unans) / len(unans)) if unans else None,
        "n_unanswerable": len(unans),
        "false_refusal_rate": (sum(r["refused"] for r in ans) / len(ans)) if ans else None,
        "n_answerable": len(ans),
    }


# ── Latency ───────────────────────────────────────────────────────────────────
def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Nearest-rank percentile (no interpolation), p in (0, 100]."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    rank = max(1, math.ceil(p / 100.0 * len(vals)))
    return vals[rank - 1]


def latency_summary(values: Sequence[float]) -> Dict[str, Any]:
    vals = [v for v in values if v is not None]
    out: Dict[str, Any] = {"n": len(vals), "p50_ms": percentile(vals, 50),
                           "p95_ms": percentile(vals, 95)}
    out["p99_ms"] = (percentile(vals, 99) if len(vals) >= 100
                     else "not available: needs at least 100 samples")
    return out


# ── Tokens and cost ───────────────────────────────────────────────────────────
# Paid-tier list prices (USD per 1M tokens). Actual cost on the free tier is $0.
# Source: https://aistudio.google.com/docs/pricing, checked 2026-11-15.
# Output price includes thinking tokens. These prices apply through 2026-12-31;
# from 2027-01-01 Google lists $1.50 input / $7.50 output for both models.
PRICES_PER_1M = {
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75},
}


def token_cost_summary(usages: List[Optional[Dict[str, Any]]], model: str) -> Dict[str, Any]:
    us = [u for u in usages if u]
    n = len(us)
    if n == 0:
        return {"n": 0}
    prompt = sum(u.get("prompt_tokens") or 0 for u in us)
    output = sum(u.get("output_tokens") or 0 for u in us)
    thinking = sum(u.get("thinking_tokens") or 0 for u in us)
    price = PRICES_PER_1M.get(model)
    cost = None
    if price:
        cost = (prompt * price["input"] + (output + thinking) * price["output"]) / 1e6
    return {
        "n": n,
        "mean_prompt_tokens": prompt / n,
        "mean_output_tokens": output / n,
        "mean_thinking_tokens": thinking / n,
        "equivalent_paid_cost_usd_total": cost,
        "equivalent_paid_cost_usd_per_query": (cost / n) if cost is not None else None,
        "actual_cost_usd": 0.0,
    }
