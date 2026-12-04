# Design decisions

One entry per decision: the options considered, the choice, and why. Newest
entries go at the bottom of each section.

---

## Verified external facts

These are checked against provider documentation at build time. Re-check before relying
on them later, because they change.

| Fact | Value found | Source | Checked |
|---|---|---|---|
| `gemini-2.0-flash` status | **Shut down** (listed under "Previous models") | https://aistudio.google.com/docs/models | 2026-11-15 |
| Current stable Flash models | `gemini-3.8-flash`, `gemini-3.6-flash`; Flash-Lite: `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` | same | 2026-11-15 |
| `gemini-2.5-flash` | Deprecated; from 2026-12-01 requests route to `gemini-3.5-flash-lite` | same | 2026-11-15 |
| Embedding models | `gemini-embedding-2` (newer, multimodal) and `gemini-embedding-001`, both listed, no deprecation notice | same | 2026-11-15 |
| Free tier | Every model above is "Free of charge" on the free tier; free-tier content **is used to improve Google's products** | https://aistudio.google.com/docs/pricing | 2026-11-15 |
| Paid price, `gemini-3.8-flash` / `gemini-3.6-flash` | $0.75 input / $3.75 output per 1M tokens (output includes thinking) through 2026-12-31; $1.50 / $7.50 from 2027-01-01 | same | 2026-11-15 |
| Free-tier rate limits | Not published per model in the docs; the docs point to the account's AI Studio rate-limit page | https://aistudio.google.com/docs/rate-limits | 2026-11-15 |
| `google-genai` SDK | v3.3.0; `HttpOptions.timeout` is in milliseconds; usage metadata includes `thoughts_token_count` | installed package | 2026-11-15 |

Still to verify, in Milestone B: Vercel Hobby limits for Python functions, Neon
free-plan limits and its inactive-project policy, and FastEmbed cross-encoder
support.

---

## Milestone A

### A1. Generation provider for the baseline
- **Options:** (a) Vertex AI as the app does today; (b) Gemini API with an AI Studio key.
- **Choice:** (b), behind a new `GEMINI_PROVIDER=aistudio` setting in `core/rag.py`. The
  default stays `vertex`, so the app's behaviour is unchanged unless the setting is set.
- **Why:** the owner has no Vertex AI credits. Prompts, temperature (0.2) and
  `max_output_tokens` (800) are identical on both paths, and retrieval is untouched.
  Each results file records the provider.

### A2. Generation and judge models
- **Options:** the same model for both; a newer model for generation and a different
  model as judge; Flash-Lite for both.
- **Choice:** generation `gemini-3.8-flash`, judge `gemini-3.6-flash` (owner's choice,
  2026-11-15).
- **Why:** the app's configured model (`gemini-2.0-flash`) is shut down, so the
  baseline cannot use it. A different judge model reduces self-preference bias when
  grading. v2 will use the same generation model, so before/after differences come
  from the pipeline, not the model.
- **Consequence:** the "legacy baseline" is the legacy *retrieval pipeline and
  prompts* with a current model. It is not a byte-for-byte replay of the deployed
  app. Results files state this.
- **Watch:** Gemini 3.x Flash models are thinking models, and `max_output_tokens`
  includes thinking tokens. If answers come back truncated (`finish_reason=MAX_TOKENS`),
  that is a measurement artifact. It is logged per answer and reported, and the budget
  is not silently changed.

### A3. Pipeline extracted to `core/pipeline.py`
- **Options:** (a) the eval adapter re-implements the orchestration from `app.py`;
  (b) move it into one function that both the app and the harness call.
- **Choice:** (b). `retrieve(query, source, trace=False)` contains the exact code moved
  from `app.py`: dense top 30, cross-encoder rerank, then MMR top 5 with λ = 0.7.
  `trace=True` additionally returns every stage's ranked list and timings.
- **Why:** with (a) the harness could quietly measure something different from what
  users get. The default path is unchanged.

### A4. Gold page convention
- **Choice:** `gold_pages` uses the **1-based PDF page index**, meaning the page
  number a PDF viewer shows in its toolbar, not the number printed on the page.
- **Why:** the loader stores 0-based `page` metadata (`core/loader.py`), and printed
  page labels differ from the index in journals (e.g. MMWR starts at p. 645). The
  legacy adapter adds 1 when scoring.

### A5. Corpus and licensing
- Four category-1 documents (public domain or CC BY 4.0); details are in
  `eval/corpus.md`.
- The CDC server refused an automated download (HTTP 403). This was not bypassed;
  the owner downloaded the PDF manually.

### A6. No OCR in the local baseline
- Tesseract is not installed on the dev machine, so `load_pdfs` leaves weak pages
  empty (8 chart/divider pages in `fed-fsr-2025-11`; none elsewhere).
- **Why acceptable:** all four PDFs are text-based. Gold labels must not point at
  pages with no extractable text. `label_helper.py` shows exactly what the pipeline
  sees.

### A7. Review flagging is not measurable on legacy
- The legacy app has no flagging and no query log (checked in `app.py` and `core/`).
- Per the instructions, the flagging metric is reported as **not available**, with no
  approximation. It becomes measurable in v2.

### A8. Free-tier quota: resumable runs and a combined judge
- **Constraint (owner's AI Studio rate-limit page, 2026-11-15):** `gemini-3.8-flash` and
  `gemini-3.6-flash` each allow **5 RPM, 250k TPM, 20 RPD** on the free tier.
- **Options:** two judge calls per answer (110 calls, about 6 days); one combined call
  (55, about 3 days); a smaller gold set.
- **Choice:** one combined judge call per answer (owner's choice). It returns the refusal
  verdict and per-claim groundedness as JSON. Answers and verdicts are cached on disk,
  so a run resumes across days and stops cleanly at the daily quota. Generation and
  judging use different models, so their quotas run in parallel.
- **Not done:** extra API keys or projects to multiply quota. That would break the
  provider's terms.
- **Consequence for Milestone B:** 20 generations/day is the whole public demo's
  capacity. The answer cache and a local (non-Gemini) reranker matter.

### A9. Gold-set type `reasoning`
- **Decision (2026-11-15, owner's decision):** answerable questions may have type
  `reasoning`. It marks a question where the answer has to be worked out from the text on
  the gold page(s), for example a comparison or an explanation, not a fact copied out.
- **Why:** the owner wrote 10 such questions and chose to keep them as their own category
  instead of forcing them into factual/numeric/definition.
- **Consequence:** the type is metadata for per-type breakdowns; it doesn't change how any
  metric is computed. Unlike `multihop`, `reasoning` has no minimum page count.

### A10. Gold-set type `technical`
- **Decision (2026-11-15, owner's decision):** answerable questions may have type
  `technical`. It marks a question about a method, architecture or technique described in
  the document (used for 4 FinLLM-overview questions).
- **Why:** the owner chose to keep these as their own category instead of relabeling them.
- **Consequence:** the type is metadata for per-type breakdowns only; it doesn't change any
  metric, and it has no minimum page count.

### A11. MMR uses the cross-encoder scores for relevance
- **Problem:** the final MMR step scored relevance as plain cosine similarity to the query,
  ignoring the cross-encoder scores. It undid most of the reranker's gain: Hit@5 fell from
  85.0% (rerank) to 62.5% (MMR), n=40.
- **Choice (2026-11-22):** `mmr_select` takes an optional `relevance` array. The pipeline
  passes the rerank scores, min-max normalised to [0, 1]. The embeddings still drive the
  diversity term. λ stays 0.7 and the funnel stays 30 → 5; λ was not tuned.
- **Index check:** `texts`, `hits` and `reranked` are all in reranked order, so the
  indices MMR returns map correctly. No misalignment bug.
- **Result (same gold set, retrieval only, n=40 answerable):**

| Stage | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| rerank (unchanged) | 52.5% | 80.0% | 85.0% | 0.656 |
| MMR before | 25.0% | 50.0% | 62.5% | 0.375 |
| MMR after | 52.5% | 80.0% | 82.5% | 0.640 |

- **Still below rerank:** Hit@5 is 82.5% vs 85.0% for rerank (one question out of 40), because
  diversity can push a correct chunk out of the final 5. At n=40 that is within noise.
- **Results files:** `eval/results/2026-11-15-legacy-current.json` (before),
  `eval/results/2026-11-22-legacy-mmr-rerank.json` (after).

### A12. Public uploads: per-upload Pinecone namespace, 5-hour expiry
- **Problem:** all uploads shared one Pinecone namespace, and vector IDs were
  md5(source|page|chunk) with source `.tmp_uploads/<filename>`. Two visitors uploading the
  same filename overwrote or read each other's data, and uploads were never deleted. For
  that reason the public demo had uploads disabled.
- **Choice (2026-12-03):** uploads are enabled for everyone. Each upload gets its own
  namespace `u-<unix seconds>-<12 hex>` (`core/upload_store.py`), so isolation is by
  construction and the creation time is in the name, which makes expiry stateless. One
  document per session; uploads over 10 MB are rejected; the temp file is deleted right
  after chunking.
- **Cleanup, three layers:**
  1. On the next upload or Clear & Start Over, the session's namespace is deleted.
  2. In-app: expired namespaces (older than 5 hours) are purged on every upload and at most
     once per 10 minutes per server process.
  3. GitHub Actions (`purge-uploads.yml`) runs `scripts/purge_uploads.py` every 30 minutes,
     so cleanup happens even when nobody visits.
- **Worst case:** a document lives about 5.5 hours (5 h TTL plus the 30-minute schedule).
- **Untouched:** the default namespace (`""`) holds the evaluation corpus; only names
  matching `u-<digits>-<12 hex>` are ever deleted.

## A13. Retry transient Gemini errors, then a fallback model

- **Problem:** the free tier intermittently returns 503 "model is currently experiencing
  high demand". One attempt then showed a generic error, and the real error was not
  visible in the Streamlit Cloud logs.
- **Choice (2026-12-03):** `generate_answer` makes up to 3 attempts on the primary model
  with 2 s then 4 s backoff, retrying only transient errors (503, 500, UNAVAILABLE,
  INTERNAL, overloaded, timeout). 429/RESOURCE_EXHAUSTED is never retried (it would waste
  quota), nor are 400/401/403/404. If `GEMINI_FALLBACK_MODEL` is set and differs from the
  primary, one further attempt is made with it. Every failed attempt is printed to the
  logs. The app shows a "Gemini is busy" message for transient failures.
- **Eval note:** `meta` records `attempts`, `fallback_model_used`, and `model` (the model
  that actually answered), so mixed-model answers in an eval run are visible.

## A14. Flowing-prose answer prompt and whole-document summaries

- **Problem:** the answer prompt (3-6 short sentences, cite every specific fact) produced
  choppy fact lists with citations everywhere. Summary requests also saw only the 5 chunks
  most similar to the question, so they covered a fraction of the document.
- **Choice (2026-12-03):** a new prompt asks for connected prose with end-of-sentence
  citations and length matched to the question. A summary-intent question
  (`core/intent.is_summary_request`) skips retrieval and sends 12 chunks evenly spaced across
  the document (sampled at upload time, each trimmed to 1200 characters) in one Gemini call
  with a dedicated summary prompt and a 1200-token output limit. `core/pipeline.retrieve` is
  unchanged.
- **Consequence:** generation results recorded before this commit (4 of 55 answers) used the
  old prompt, so future generation runs are not directly comparable to them. Retrieval
  metrics are unaffected.
- **Also:** the auto-generated sidebar page list is hidden and Chat, Evaluation, and (outside
  the public demo) Pipeline Console are linked explicitly. Streamlit's XSRF protection and
  CORS defaults are re-enabled by removing the `enableXsrfProtection = false` and
  `enableCORS = false` overrides.

## A15. Thinking budget, longer outputs, full-history memory, detailed teaching prompt

- **Problem:** answers stopped mid-sentence and some follow-ups returned nothing. Thinking
  tokens count against `max_output_tokens` (800, summaries 1200), so a thinking model could
  spend the whole budget before or while writing. Each question was also handled alone, so
  "give me an example of it" searched for the literal words and the model asked what "it"
  meant. Answers were 2-4 sentence definitions, too shallow for a curious 15-year-old.
- **Choice (2026-12-04):**
  - AI Studio calls send a low thinking level (`GEMINI_THINKING`, default `low`; `off` maps to
    `minimal`, `default` sends nothing; skipped for gemini-1.x/2.0; one retry without it if
    the API returns a 400 about thinking). Output limits are 4096 tokens for answers and
    summaries (`GEMINI_MAX_OUTPUT_TOKENS`).
  - Empty text is never shown: an empty `MAX_TOKENS` response is retried once at minimal
    thinking, any other empty response becomes `EmptyResponse: finish_reason=...` and the
    app shows its generic error. Non-empty `MAX_TOKENS` text is trimmed back to the last
    complete sentence plus " ...(answer shortened)" (`_trim_to_sentence`). `meta["finish_reason"]`
    is still recorded.
  - Memory costs no extra Gemini calls. The app passes the whole session history to
    `generate_answer(history=...)`; it keeps the most recent turns within ~12,000 characters
    (oldest dropped first, turns kept whole, message text only, no source text). On AI Studio
    these go as real multi-turn `contents` with the document context on the last user turn;
    Vertex gets a "Conversation so far" block. For retrieval, a follow-up (`is_followup`)
    is prefixed with the most recent earlier user question that was not itself a follow-up
    (`build_retrieval_query`), so "another example" still resolves to the original topic.
    A "more/detail" follow-up after a summary request stays in summary mode.
  - The prompt now asks for detailed teaching with no sentence caps: definition, how it
    works, why it matters, examples, strictly on topic, short headings only when they help.
- **Consequence:** the model may add an everyday example or analogy that is not in the
  document, but only framed as an illustration and without citations. The groundedness
  judge may count such passages as unsupported claims. Eval generation runs after this
  change are not comparable with the 4 earlier answers (different prompt, thinking and limits).
