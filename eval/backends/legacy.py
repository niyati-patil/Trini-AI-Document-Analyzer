# eval/backends/legacy.py
# ──────────────────────────────────────────────────────────────────────────────
# Adapter for the current app (Streamlit + Pinecone + cross-encoder + MMR).
# It calls the app's own code (core/pipeline.retrieve and core/rag.generate_answer)
# and only translates results into the backend-neutral shape in base.py.
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import os
from typing import Any, Dict, List

from eval.corpus import REPO_ROOT, legacy_source
from eval.llm_util import (DiskCache, Pacer, QuotaExhausted, backoff_sleep,
                           cache_key, classify_error)

MAX_TRANSIENT_RETRIES = 3


def to_chunk(hit: Dict[str, Any], doc_key: str) -> Dict[str, Any]:
    """Legacy hit (0-based float page from Pinecone) → neutral chunk (1-based pages)."""
    from core.embeddings import make_vector_id
    page0 = int(float(hit["page"])) if hit.get("page") is not None else None
    page1 = page0 + 1 if page0 is not None else None
    return {
        "chunk_id": make_vector_id(str(hit.get("source")), hit.get("page"), hit.get("chunk")),
        "doc_key": doc_key,
        "page_start": page1,
        "page_end": page1,       # legacy chunks never span pages (one Doc per page)
        "score": hit.get("rerank_score", hit.get("score")),
        "text": hit.get("text", ""),
        "_raw": hit,             # original hit, passed back to generate_answer unchanged
    }


class LegacyBackend:
    name = "legacy"
    stage_names = ["dense", "rerank", "mmr"]

    def __init__(self) -> None:
        os.chdir(REPO_ROOT)  # the app's source strings are relative to the repo root
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
        from core import rag
        self._rag = rag
        self.generation_model = rag.GEMINI_MODEL
        self.provider = rag.GEMINI_PROVIDER
        self._doc_of_source: Dict[str, str] = {}
        self._cache = DiskCache("generation")
        self._pacer = Pacer()

    # ── validation ────────────────────────────────────────────────────────────
    def validate(self, doc_keys: List[str]) -> None:
        from core.embeddings import embed_query, search
        q = embed_query("validation probe")
        missing = []
        for key in sorted(set(doc_keys)):
            src = legacy_source(key)
            self._doc_of_source[src] = key
            if not search(q, top_k=1, source=src):
                missing.append(f"{key} (source={src!r})")
        if missing:
            raise RuntimeError(
                "No vectors in Pinecone for: " + ", ".join(missing)
                + ". Run `python -m eval.ingest_corpus` first.")

    # ── retrieval ─────────────────────────────────────────────────────────────
    def retrieve(self, question: str, doc_key: str) -> Dict[str, Any]:
        from core.pipeline import retrieve
        r = retrieve(question, source=legacy_source(doc_key), trace=True)
        stages = {s: [to_chunk(h, doc_key) for h in r["stages"][s]] for s in self.stage_names}
        return {"stages": stages, "final": stages["mmr"], "timings_ms": r["timings_ms"]}

    # ── generation ────────────────────────────────────────────────────────────
    def _key(self, question: str, raw_hits: List[Dict[str, Any]]) -> Dict[str, Any]:
        rag = self._rag
        context, labels = rag._build_context(raw_hits, max_chars=12_000)
        prompt = rag.USER_TEMPLATE.format(question=question, context=context)
        payload = {
            "provider": self.provider, "model": self.generation_model,
            "system": rag.SYSTEM_INSTRUCTIONS, "prompt": prompt,
            "temperature": rag.TEMPERATURE, "max_output_tokens": rag.MAX_OUTPUT_TOKENS,
        }
        return {"key": cache_key(payload), "context": context, "labels": labels}

    def generate(self, question: str, final: List[Dict[str, Any]]) -> Dict[str, Any]:
        raw = [c["_raw"] for c in final]
        k = self._key(question, raw)
        hit = self._cache.get(k["key"])
        if hit is not None:
            return {**hit, "cached": True}

        attempts = 0
        while True:
            attempts += 1
            self._pacer.wait()
            answer, meta = self._rag.generate_answer(question, raw, return_meta=True)
            kind = classify_error(meta["error"]) if meta["fallback_used"] else None
            if kind == "quota":
                raise QuotaExhausted(meta["error"])
            if kind == "transient" and attempts <= MAX_TRANSIENT_RETRIES:
                waited = backoff_sleep(attempts - 1)
                print(f"    transient error, retried after {waited:.0f}s: {meta['error'][:90]}")
                continue
            break

        result = {
            "answer": answer,
            "context": k["context"],
            "num_sources_supplied": meta["num_sources_supplied"],
            "usage": meta["usage"],
            "latency_ms": meta["latency_ms"],
            "finish_reason": meta["finish_reason"],
            "error": meta["error"],
            "fallback_used": meta["fallback_used"] or meta["empty_context"],
            "model": self.generation_model,
            "provider": self.provider,
            "attempts": attempts,
        }
        # Only successful generations are cached; failures are retried on the next run.
        if not result["fallback_used"]:
            self._cache.put(k["key"], result)
        return {**result, "cached": False}
