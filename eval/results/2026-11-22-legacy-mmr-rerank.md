# Eval results: 2026-11-22-legacy-mmr-rerank

Status: **partial** · commit `2a376d7` (dirty tree) · generation `gemini-3.8-flash` (aistudio) · skipped (--retrieval-only) · skipped (--retrieval-only)

Questions: 55 (40 answerable, 15 unanswerable)

## Retrieval (answerable questions)

| Stage | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| dense | 40 | 25.0% | 50.0% | 72.5% | 82.5% | 0.428 |
| rerank | 40 | 52.5% | 80.0% | 85.0% | 92.5% | 0.656 |
| mmr | 40 | 52.5% | 80.0% | 82.5% | n/a | 0.640 |

## Generation

| Metric | Value | n |
|---|---|---|
| Answers with all-valid citations | n/a | 0 |
| Invented citations (count) | n/a | 0 |
| Answers with no citations | n/a | 0 |
| Claims supported by context | n/a | 0 claims |
| Fully grounded answers | n/a | 0 |
| Correct refusal rate (unanswerable) | n/a | 0 |
| False refusal rate (answerable) | n/a | 0 |
| Review flagging | not available: the legacy app has no review flagging or query log (docs/decisions.md A7) | - |
| Truncated answers (MAX_TOKENS) | 0 | 0 |

## Latency (ms)

| Stage | n | p50 | p95 | p99 |
|---|---|---|---|---|
| embed_query | 55 | 19 | 28 | not available: needs at least 100 samples |
| dense | 55 | 70 | 122 | not available: needs at least 100 samples |
| rerank | 55 | 2039 | 2511 | not available: needs at least 100 samples |
| mmr | 55 | 959 | 1284 | not available: needs at least 100 samples |
| generation | 0 | n/a | n/a | not available: needs at least 100 samples |
| end_to_end | 0 | n/a | n/a | not available: needs at least 100 samples |
