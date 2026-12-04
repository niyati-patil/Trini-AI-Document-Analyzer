# core/rag.py
# ──────────────────────────────────────────────────────────────────────────────
# Answer generation using Google Gemini 2.0 Flash via Vertex AI.
# Project : genai-chatsearch
# Region  : us-east4
# Model   : gemini-2.0-flash
#
# Authentication: on Google Cloud Run, Application Default Credentials (ADC)
# are set automatically — no key file needed.
# For local development, run:  gcloud auth application-default login
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import os
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ── Vertex AI Config ──────────────────────────────────────────────────────────
GCP_PROJECT = os.getenv("GCP_PROJECT",  "genai-chatsearch")
GCP_REGION = os.getenv("GCP_REGION",   "us-east4")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
# Optional second model tried once after the primary keeps failing transiently.
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()

# ── Provider switch ───────────────────────────────────────────────────────────
# "vertex"   (default) : Vertex AI with Application Default Credentials.
# "aistudio"           : Gemini API with an AI Studio key (GEMINI_API_KEY).
#                        Used by the evaluation baseline (no Vertex credits).
# Prompts and generation parameters are identical for both providers.
GEMINI_PROVIDER = os.getenv("GEMINI_PROVIDER", "vertex").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
# The SDK also sends this as the server deadline (X-Server-Timeout); thinking models can take >60 s.
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "180000"))

# Retry plan for transient errors: 3 attempts on the primary, 2s then 4s apart.
_RETRY_DELAYS = (2, 4)
_sleep = time.sleep  # patchable so tests don't wait

TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = 800


# ── Vertex AI initialisation (cached) ────────────────────────────────────────
_VERTEX_INIT = False


def _init_vertex() -> None:
    """
    Initialise Vertex AI once per process.
    On Cloud Run, ADC picks up credentials from the attached service account
    automatically — nothing extra needed.
    Locally: run `gcloud auth application-default login` first.
    """
    global _VERTEX_INIT
    if not _VERTEX_INIT:
        import vertexai
        vertexai.init(project=GCP_PROJECT, location=GCP_REGION)
        _VERTEX_INIT = True


# ── Prompt templates ──────────────────────────────────────────────────────────
SYSTEM_INSTRUCTIONS = """\
You are Trini, a friendly and patient document assistant.
Your job is to explain complex document content clearly and simply, \
as if you are explaining it to a curious 15-year-old.
Use only the information in the context. Do not invent or guess facts.
If the context does not answer the question, say so clearly and kindly.
Write in natural, connected prose that flows from one idea to the next.
Cite sources with bracketed numbers like [1] or [2] that refer to the \
numbered sources in the context.\
"""

USER_TEMPLATE = """\
Question:
{question}

Context (with numbered sources):
{context}

Instructions:
- Write a friendly answer in plain language, in connected sentences with \
natural transitions rather than a list of separate facts.
- Match the length to the question: 2-4 sentences for a direct question, \
one or two short paragraphs for an explanation.
- Put each citation at the end of the sentence or clause it supports. Do not \
cite after every phrase, and avoid stacking many citations in one spot.
- Use bullet points only if the user asks for a list.
- Do NOT include raw file paths, just the bracketed numbers.
- Answer directly without any preamble or introduction.\
"""

SUMMARY_TEMPLATE = """\
Request:
{question}

Context (numbered sources, given in document order):
{context}

Instructions:
Write a clear overview of the whole document: open with one sentence on what \
the document is and its purpose, then 2-3 short paragraphs covering the main \
ideas in the order they appear, then one sentence on the key takeaway. \
Cite sources at the end of sentences, not after every phrase. \
Use plain language, do NOT include raw file paths, and answer directly \
without any preamble.\
"""

# Summaries cover a whole document, so they may be longer than a normal answer.
SUMMARY_MAX_OUTPUT_TOKENS = 1200


# ── Public API ────────────────────────────────────────────────────────────────
_TRANSIENT_MARKERS = (
    "503", "unavailable", "500", "internal", "overloaded", "high demand",
    "timeout", "timed out", "deadline",
)
_NON_TRANSIENT_MARKERS = (
    "429", "resource_exhausted", "400", "401", "403", "404",
    "invalid_argument", "permission_denied", "unauthenticated", "not_found",
)


def _is_transient(exc: Any) -> bool:
    """True for busy/server-side/timeout errors worth retrying. Quota (429) and
    client errors (400/401/403/404) are never transient."""
    text = f"{type(exc).__name__} {exc}".lower()
    if any(m in text for m in _NON_TRANSIENT_MARKERS):
        return False
    return any(m in text for m in _TRANSIENT_MARKERS)


def _fmt_page(page: Any) -> str:
    """
    Normalise a page value for display. Pinecone returns numeric
    metadata as float (protobuf Struct has no int type), so
    page=10 comes back as 10.0 — cast it back to a clean int.
    Anything missing/non-numeric renders as "-" instead of raising.
    """
    if isinstance(page, bool):
        return "-"
    if isinstance(page, (int, float)):
        return str(int(page))
    return "-"


def generate_answer(
    query: str,
    hits: List[Dict[str, Any]],
    max_chars_context: int = 12_000,
    return_meta: bool = False,
    mode: str = "answer",
):
    """
    Generate a cited, plain-English answer from retrieved chunks.

    Parameters
    ----------
    query             : the user's question
    hits              : ranked list of chunk dicts  {"text", "source", "page", …}
    max_chars_context : safety cap on total context length sent to the model
    mode              : "answer" (default) or "summary" (whole-document overview)
    return_meta       : if True, return (answer, meta) instead of just the answer.
                        meta = {"fallback_used", "empty_context", "error", "usage",
                        "latency_ms", "model", "provider", "finish_reason",
                        "context_labels", "num_sources_supplied", "mode"}.
                        Used by the evaluation harness; the app leaves it False.

    Returns
    -------
    str — Gemini's answer with inline citations, or a readable fallback.
    (or a (str, dict) tuple when return_meta=True)
    """
    context, labels = _build_context(hits, max_chars=max_chars_context)
    meta: Dict[str, Any] = {
        "fallback_used": False,
        "empty_context": False,
        "error": None,
        "usage": None,
        "latency_ms": None,
        "model": GEMINI_MODEL,
        "attempts": 0,
        "fallback_model_used": False,
        "provider": GEMINI_PROVIDER,
        "finish_reason": None,
        "context_labels": labels,
        "num_sources_supplied": len(labels),
        "mode": mode,
    }

    def _out(text: str):
        return (text, meta) if return_meta else text

    if not context.strip():
        meta["empty_context"] = True
        return _out(
            "I couldn't find any relevant text in the document to answer "
            "your question. Try rephrasing or uploading a different document."
        )

    plan = [GEMINI_MODEL] * (len(_RETRY_DELAYS) + 1)
    use_fallback = bool(GEMINI_FALLBACK_MODEL) and GEMINI_FALLBACK_MODEL != GEMINI_MODEL

    t0 = time.perf_counter()
    last_exc: Exception | None = None
    try:
        n = 0
        while True:
            model = plan[n] if n < len(plan) else GEMINI_FALLBACK_MODEL
            n += 1
            meta["attempts"] = n
            meta["model"] = model
            meta["fallback_model_used"] = n > len(plan)
            try:
                text, usage, finish = _generate_with_gemini(query, context, model=model, mode=mode)
                meta.update(usage=usage, finish_reason=finish)
                return _out(text)
            except Exception as exc:
                last_exc = exc
                print(f"[rag.py] Gemini attempt {n} ({model}) failed: "
                      f"{type(exc).__name__}: {exc}")
                if not _is_transient(exc):
                    break
                if n < len(plan):
                    _sleep(_RETRY_DELAYS[n - 1])
                elif n == len(plan) and use_fallback:
                    continue
                else:
                    break
        meta.update(fallback_used=True,
                    error=f"{type(last_exc).__name__}: {last_exc}")
        return _out(_fallback_extract(query, hits))
    finally:
        meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0


# ── Context builder ───────────────────────────────────────────────────────────
def _build_context(
    hits: List[Dict[str, Any]],
    max_chars: int = 12_000,
) -> tuple[str, List[str]]:
    """
    Format retrieved chunks as a numbered source list:

        [1] SOURCE=report.pdf  PAGE=3
            <chunk text>

        [2] SOURCE=report.pdf  PAGE=7
            <chunk text>
        …

    Returns (context_string, citation_labels).
    """
    parts: List[str] = []
    citation_map: List[str] = []
    running = 0

    for i, h in enumerate(hits, start=1):
        src = h.get("source", "Unknown source")
        page = _fmt_page(h.get("page"))
        txt = (h.get("text") or "").strip()
        label = f"[{i}] SOURCE={src}  PAGE={page}"
        block = f"{label}\n{txt}\n"

        if running + len(block) > max_chars:
            remaining = max_chars - running
            if remaining <= 0:
                break
            block = block[:remaining]

        parts.append(block)
        citation_map.append(f"{Path(str(src)).name} (page {page})")
        running += len(block)

        if running >= max_chars:
            break

    return "\n\n".join(parts), citation_map


# ── Gemini backend ────────────────────────────────────────────────────────────
def _generate_with_gemini(query: str, context: str, model: str = GEMINI_MODEL,
                          mode: str = "answer"):
    """
    Call Gemini and return (answer_text, usage_dict_or_None, finish_reason_or_None).
    Dispatches on GEMINI_PROVIDER; prompts and parameters are the same for both.
    """
    template = SUMMARY_TEMPLATE if mode == "summary" else USER_TEMPLATE
    max_tokens = SUMMARY_MAX_OUTPUT_TOKENS if mode == "summary" else MAX_OUTPUT_TOKENS
    prompt = template.format(question=query, context=context)
    if GEMINI_PROVIDER == "aistudio":
        return _generate_with_aistudio(prompt, model, max_tokens)
    if GEMINI_PROVIDER != "vertex":
        raise ValueError(
            f"Unknown GEMINI_PROVIDER={GEMINI_PROVIDER!r} (use 'vertex' or 'aistudio')")
    return _generate_with_vertex(prompt, model, max_tokens)


def _generate_with_vertex(prompt: str, model_name: str = GEMINI_MODEL,
                          max_tokens: int = MAX_OUTPUT_TOKENS):
    """Vertex AI path (original behaviour)."""
    _init_vertex()

    from vertexai.generative_models import GenerativeModel, GenerationConfig

    model = GenerativeModel(
        model_name=model_name,
        system_instruction=SYSTEM_INSTRUCTIONS,
    )

    response = model.generate_content(
        prompt,
        generation_config=GenerationConfig(
            temperature=TEMPERATURE,              # low temperature → factual, consistent answers
            max_output_tokens=max_tokens,
        ),
    )

    usage = None
    um = getattr(response, "usage_metadata", None)
    if um is not None:
        usage = {
            "prompt_tokens": getattr(um, "prompt_token_count", None),
            "output_tokens": getattr(um, "candidates_token_count", None),
            "thinking_tokens": None,
            "total_tokens": getattr(um, "total_token_count", None),
        }
    return response.text.strip(), usage, None


_GENAI_CLIENT = None


def _get_genai_client():
    """Create the Gemini API (AI Studio) client once per process."""
    global _GENAI_CLIENT
    if _GENAI_CLIENT is None:
        if not GEMINI_API_KEY:
            raise EnvironmentError(
                "GEMINI_PROVIDER=aistudio but GEMINI_API_KEY is not set. "
                "Add it to your .env file.")
        from google import genai
        from google.genai import types
        _GENAI_CLIENT = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )
    return _GENAI_CLIENT


def _generate_with_aistudio(prompt: str, model: str = GEMINI_MODEL,
                            max_tokens: int = MAX_OUTPUT_TOKENS):
    """Gemini API path, using an AI Studio key."""
    from google.genai import types

    client = _get_genai_client()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTIONS,
            temperature=TEMPERATURE,
            max_output_tokens=max_tokens,
        ),
    )

    finish = None
    if response.candidates:
        fr = response.candidates[0].finish_reason
        finish = getattr(fr, "name", None) or (str(fr) if fr is not None else None)

    text = response.text
    if not text:
        raise RuntimeError(f"Gemini returned no text (finish_reason={finish})")

    um = response.usage_metadata
    usage = None
    if um is not None:
        usage = {
            "prompt_tokens": um.prompt_token_count,
            "output_tokens": um.candidates_token_count,
            "thinking_tokens": um.thoughts_token_count,
            "total_tokens": um.total_token_count,
        }
    return text.strip(), usage, finish


# ── No-LLM fallback ───────────────────────────────────────────────────────────
def _fallback_extract(query: str, hits: List[Dict[str, Any]]) -> str:
    """
    Shown when Gemini is unavailable (e.g. local dev without ADC set up).
    Displays the most relevant raw excerpts in a readable format.
    """
    if not hits:
        return "No retrieved evidence to answer the question."

    prioritised = _prioritise_conclusionish(hits)

    lines = ["**Here's what I found in your document:**", ""]
    for i, h in enumerate(prioritised[:4], start=1):
        src = h.get("source", "Unknown")
        page = _fmt_page(h.get("page"))
        text = (h.get("text") or "").strip().replace("\n", " ")
        snippet = textwrap.shorten(text, width=400, placeholder="…")
        lines.append(f"**[{i}] {Path(str(src)).name} — page {page}**")
        lines.append(snippet)
        lines.append("")

    lines.append(
        "_Note: AI explanation is unavailable right now. "
        "Showing raw excerpts from your document._"
    )
    return "\n".join(lines)


def _prioritise_conclusionish(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Heuristic: surface chunks that contain conclusion/results language first."""
    KEYWORDS = (
        "conclusion", "results", "findings", "outcome",
        "discussion", "summary", "key", "important", "main",
    )

    def score(h: Dict[str, Any]) -> int:
        t = (h.get("text") or "").lower()
        return sum(1 for k in KEYWORDS if k in t)

    return sorted(hits, key=score, reverse=True)
