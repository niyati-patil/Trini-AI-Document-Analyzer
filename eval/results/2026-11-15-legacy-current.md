# Eval results: 2026-11-15-legacy-current

Status: **partial** · commit `6e6cfd5` · generation `gemini-3.8-flash` (aistudio) · 4/55 generated · 4/55 judged

Questions: 55 (40 answerable, 15 unanswerable)

## Retrieval (answerable questions)

| Stage | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| dense | 40 | 25.0% | 50.0% | 72.5% | 82.5% | 0.428 |
| rerank | 40 | 52.5% | 80.0% | 85.0% | 92.5% | 0.656 |
| mmr | 40 | 25.0% | 50.0% | 62.5% | n/a | 0.375 |

## Generation

| Metric | Value | n |
|---|---|---|
| Answers with all-valid citations | 100.0% | 4 |
| Invented citations (count) | 0 | 4 |
| Answers with no citations | 1 | 4 |
| Claims supported by context | 90.9% | 11 claims |
| Fully grounded answers | 75.0% | 4 |
| Correct refusal rate (unanswerable) | n/a | 0 |
| False refusal rate (answerable) | 0.0% | 4 |
| Review flagging | not available: the legacy app has no review flagging or query log (docs/decisions.md A7) | - |
| Truncated answers (MAX_TOKENS) | 1 | 4 |

## Latency (ms)

| Stage | n | p50 | p95 | p99 |
|---|---|---|---|---|
| embed_query | 55 | 17 | 21 | not available: needs at least 100 samples |
| dense | 55 | 38 | 86 | not available: needs at least 100 samples |
| rerank | 55 | 2143 | 2374 | not available: needs at least 100 samples |
| mmr | 55 | 1014 | 1133 | not available: needs at least 100 samples |
| generation | 4 | 81357 | 98432 | not available: needs at least 100 samples |
| end_to_end | 4 | 84269 | 101327 | not available: needs at least 100 samples |

## Tokens and cost (generation)

Mean per query: 1770 prompt, 75 output, 558 thinking tokens. Equivalent paid cost $0.00370/query (n=4). Actual cost on the free tier: $0.
