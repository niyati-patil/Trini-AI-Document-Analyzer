# core/pipeline.py
# ──────────────────────────────────────────────────────────────────────────────
# The retrieval pipeline used by the chat app, in one place so the app and the
# evaluation harness run exactly the same code:
#
#   Pinecone dense search (top 30, filtered to the active document)
#     → cross-encoder rerank (reorders all 30)
#     → MMR diversity filter (picks 5, λ = 0.7)
#
# Moved verbatim from app.py; parameters and behaviour are unchanged.
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from core.embeddings import embed_query, embed_texts, mmr_select, search

DENSE_TOP_K = 30
FINAL_TOP_K = 5
MMR_LAMBDA = 0.7


def retrieve(
    query: str,
    source: Optional[str],
    trace: bool = False,
    namespace: Optional[str] = None,
) -> Any:
    """
    Run retrieval for `query` against the document whose Pinecone "source"
    metadata equals `source`.

    trace=False (the app): returns the final list of hits (≤ 5), as before.
    trace=True  (the eval harness): returns a dict with every stage's ranked
    list and per-stage timings in milliseconds:
        {"final": [...],
         "stages": {"dense": [...], "rerank": [...], "mmr": [...]},
         "timings_ms": {"embed_query", "dense", "rerank", "mmr"}}
    """
    from core.reranker import rerank_scores

    timings: Dict[str, float] = {}

    t = time.perf_counter()
    qvec = embed_query(query)
    timings["embed_query"] = _ms(t)

    t = time.perf_counter()
    hits = search(qvec, top_k=DENSE_TOP_K, source=source, namespace=namespace)
    timings["dense"] = _ms(t)
    dense = list(hits)

    if not hits:
        if not trace:
            return []
        return {"final": [], "stages": {"dense": [], "rerank": [], "mmr": []},
                "timings_ms": timings}

    texts = [h["text"] for h in hits]

    # Rerank with cross-encoder
    t = time.perf_counter()
    scores = rerank_scores(query, texts)
    order = np.argsort(-scores)
    hits = [hits[i] for i in order]
    timings["rerank"] = _ms(t)
    reranked = [{**h, "rerank_score": float(scores[i])} for h, i in zip(hits, order)]
    texts = [hits[i]["text"] for i in range(len(hits))]

    # MMR diversity filter
    t = time.perf_counter()
    sel = mmr_select(qvec, texts, embed_texts,
                     top_k=FINAL_TOP_K, lambda_relevance=MMR_LAMBDA,
                     relevance=scores[order])
    final = [hits[i] for i in sel]
    timings["mmr"] = _ms(t)

    if not trace:
        return final
    return {
        "final": final,
        "stages": {"dense": dense, "rerank": reranked,
                   "mmr": [reranked[i] for i in sel]},
        "timings_ms": timings,
    }


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0
