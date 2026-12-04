# Roadmap

Planned upgrades, in order. Every milestone is measured with the same gold set and harness (`eval/`), so results stay comparable.

## Next

- Finish the 55-question generation run (4 of 55 done so far; the free tier allows 20 requests/day).
- Measure judge-vs-human agreement (percent agreement and Cohen's kappa) using `eval/agreement.py`.
- ~~Fix MMR to use the rerank scores instead of plain similarity.~~ Done (decision A11): MMR Hit@5 went from 62.5% to 82.5% (n=40); rerank alone is 85.0%. Hit@1 is 25.0% → 52.5%.

## Milestone B: rebuild

- Backend: FastAPI, with HTMX (or a React front end on top of the API).
- Storage: Neon Postgres with pgvector.
- Hosting: Vercel.
- Per-user isolated uploads, with deletion.

## Milestone C: re-measure

- Re-run the same gold set and harness on the rebuilt system.
- Publish the before/after comparison on the `/evaluation` page.

## Known issues to fix

- ~~Shared Pinecone index in upload mode: vector IDs can collide across users, and there is no per-user isolation.~~ Fixed by A12 (per-upload namespace, 5-hour expiry).
- ~~The 800-token output cap truncates some answers on thinking models.~~ Fixed by A15 (low thinking, 4096-token limits, never-blank answers).
