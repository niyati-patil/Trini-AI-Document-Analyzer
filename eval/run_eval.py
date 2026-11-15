# eval/run_eval.py
# ──────────────────────────────────────────────────────────────────────────────
# Runs the gold set through a backend, computes every metric, and writes
#   eval/results/<date>-<backend>-<config>.json   (full detail, per question)
#   eval/results/<date>-<backend>-<config>.md     (summary tables)
#
#   python -m eval.run_eval --backend legacy --config current
#   python -m eval.run_eval --backend legacy --config current --retrieval-only
#   python -m eval.run_eval --backend legacy --config current --shuffle-retrieval
#   python -m eval.run_eval --inject-fault
#   python -m eval.run_eval --backend legacy --config current --show q007
#
# Free-tier quota is 20 requests/day per model. Generations and judge verdicts are
# cached, so running this once a day continues where the last run stopped. The
# results file says "partial" until every question is generated and judged.
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import subprocess
import sys
from typing import Any, Dict, List

from eval import metrics as M
from eval.corpus import REPO_ROOT
from eval.llm_util import RPD_LIMIT, QuotaExhausted

GOLD_PATH = REPO_ROOT / "eval" / "gold_set.json"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
HUMAN_REVIEW_PATH = REPO_ROOT / "eval" / "human_review.csv"
HUMAN_REVIEW_N = 10
HUMAN_REVIEW_SEED = 42


def get_backend(name: str):
    if name == "legacy":
        from eval.backends.legacy import LegacyBackend
        return LegacyBackend()
    raise SystemExit(f"Unknown backend {name!r} (v2 arrives in Milestone C)")


def git_state() -> Dict[str, Any]:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True,
                              text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def strip_private(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{k: v for k, v in c.items() if not k.startswith("_")} for c in chunks]


# ── Injected fault (verification step 3) ─────────────────────────────────────
def inject_fault() -> int:
    answer = ("Med-PaLM reached 67.6% accuracy on MedQA [1]. "
              "It was also trained on photographs of cats [9].")
    c = M.citation_check(answer, num_sources_supplied=5)
    ok = c["invented"] == [9] and not c["all_valid"]
    print(f"Injected answer with 5 sources supplied:\n  {answer}\n"
          f"Detected citations: {c['citations']}, invented: {c['invented']}\n"
          f"{'PASS' if ok else 'FAIL'}: invented citation "
          f"{'was' if ok else 'was NOT'} caught")
    return 0 if ok else 1


# ── Main run ──────────────────────────────────────────────────────────────────
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="legacy")
    ap.add_argument("--config", default="current")
    ap.add_argument("--gold", default=str(GOLD_PATH))
    ap.add_argument("--retrieval-only", action="store_true",
                    help="retrieval metrics only; makes no LLM calls")
    ap.add_argument("--shuffle-retrieval", action="store_true",
                    help="negative control: give each question another question's results")
    ap.add_argument("--inject-fault", action="store_true",
                    help="check that an invented citation is caught, then exit")
    ap.add_argument("--max-generations", type=int, default=RPD_LIMIT,
                    help="new (uncached) generation calls allowed this run")
    ap.add_argument("--max-judgements", type=int, default=RPD_LIMIT,
                    help="new (uncached) judge calls allowed this run")
    ap.add_argument("--show", metavar="ID", help="print the per-stage ranked pages for one question")
    args = ap.parse_args()

    if args.inject_fault:
        return inject_fault()

    from eval.label_helper import validate_gold
    gold = json.loads(open(args.gold, encoding="utf-8").read())
    problems = validate_gold(gold)
    if problems:
        print("Gold set is invalid; run `python -m eval.label_helper check`:")
        for p in problems[:20]:
            print("  -", p)
        return 1
    gold_hash = hashlib.sha256(open(args.gold, "rb").read()).hexdigest()

    backend = get_backend(args.backend)
    backend.validate([q["doc_key"] for q in gold])
    print(f"Backend {backend.name}: {len(gold)} questions, stages {backend.stage_names}")

    # 1) Retrieval: free, so it always runs for every question.
    per_q: List[Dict[str, Any]] = []
    for i, q in enumerate(gold, 1):
        r = backend.retrieve(q["question"], q["doc_key"])
        per_q.append({**q, "stages": r["stages"], "final": r["final"],
                      "timings_ms": r["timings_ms"]})
        print(f"  retrieved {i}/{len(gold)}  {q['id']}", end="\r")
    print()

    if args.show:
        return show_question(per_q, args.show, backend.stage_names)

    answerable = [q for q in per_q if q["answerable"]]
    retrieval = {s: M.retrieval_metrics(answerable, s) for s in backend.stage_names}

    if args.shuffle_retrieval:
        return negative_control(answerable, retrieval, backend.stage_names)

    # 2) Generation and 3) judging: quota-limited, cached, resumable.
    gen_status = judge_status = "skipped (--retrieval-only)"
    if not args.retrieval_only:
        gen_status = run_generation(backend, per_q, args.max_generations)
        judge_status = run_judging(per_q, args.max_judgements)

    report = build_report(args, backend, gold_hash, per_q, retrieval, gen_status, judge_status)
    write_outputs(args, report)
    maybe_write_human_review(per_q)
    return 0


def run_generation(backend, per_q, max_new: int) -> str:
    new = 0
    for q in per_q:
        if new >= max_new:
            break
        try:
            g = backend.generate(q["question"], q["final"])
        except QuotaExhausted as exc:
            print(f"  generation quota exhausted: {str(exc)[:100]}")
            break
        q["generation"] = g
        if not g["cached"]:
            new += 1
            print(f"  generated {q['id']}  ({new} new call(s) this run)"
                  + ("  [FAILED: " + str(g["error"])[:60] + "]" if g["fallback_used"] else ""))
    # Pick up cached answers for questions after the stopping point.
    for q in per_q:
        if "generation" not in q:
            k = backend._key(q["question"], [c["_raw"] for c in q["final"]])
            hit = backend._cache.get(k["key"])
            if hit is not None:
                q["generation"] = {**hit, "cached": True}
    done = sum(1 for q in per_q if q.get("generation") and not q["generation"]["fallback_used"])
    return f"{done}/{len(per_q)} generated"


def run_judging(per_q, max_new: int) -> str:
    from eval.judge import Judge
    judge = Judge()
    new = 0
    for q in per_q:
        g = q.get("generation")
        if not g or g["fallback_used"]:
            continue
        if new >= max_new:
            # Still read cached verdicts without calling the API.
            v = judge._cache.get(_judge_key(judge, q))
            if v is not None:
                q["verdict"] = {**v, "cached": True}
            continue
        try:
            v = judge.judge(q["question"], g["context"], g["answer"])
        except QuotaExhausted as exc:
            print(f"  judge quota exhausted: {str(exc)[:100]}")
            max_new = new  # stop calling; keep reading cache
            continue
        q["verdict"] = v
        if not v.get("cached"):
            new += 1
            print(f"  judged {q['id']}  ({new} new call(s) this run)"
                  + (f"  [ERROR: {v['error'][:60]}]" if v.get("error") else ""))
    done = sum(1 for q in per_q if q.get("verdict") and not q["verdict"].get("error"))
    return f"{done}/{len(per_q)} judged"


def _judge_key(judge, q) -> str:
    from eval.judge import (JUDGE_MAX_OUTPUT_TOKENS, JUDGE_PROMPT_VERSION, JUDGE_SYSTEM,
                            JUDGE_TEMPERATURE, JUDGE_USER)
    from eval.llm_util import cache_key
    g = q["generation"]
    prompt = JUDGE_USER.format(question=q["question"], context=g["context"], answer=g["answer"])
    return cache_key({"model": judge.model, "system": JUDGE_SYSTEM, "prompt": prompt,
                      "temperature": JUDGE_TEMPERATURE,
                      "max_output_tokens": JUDGE_MAX_OUTPUT_TOKENS,
                      "version": JUDGE_PROMPT_VERSION})


def build_report(args, backend, gold_hash, per_q, retrieval, gen_status, judge_status):
    gen_ok = [q for q in per_q if q.get("generation") and not q["generation"]["fallback_used"]]
    judged = [q for q in gen_ok if q.get("verdict") and not q["verdict"].get("error")]
    complete = len(judged) == len(per_q)

    citation = M.citation_metrics([
        {"answer": q["generation"]["answer"],
         "num_sources_supplied": q["generation"]["num_sources_supplied"]}
        for q in gen_ok if q["answerable"]])
    refusal = M.refusal_metrics([{"answerable": q["answerable"],
                                  "refused": q["verdict"]["refused"]} for q in judged])
    grounded = M.groundedness_metrics([q["verdict"] for q in judged
                                       if q["answerable"] and not q["verdict"]["refused"]])

    stage_lat = {s: M.latency_summary([q["timings_ms"].get(s) for q in per_q])
                 for s in ["embed_query"] + backend.stage_names}
    gen_lat = M.latency_summary([q["generation"]["latency_ms"] for q in gen_ok])
    e2e = M.latency_summary([sum(v for v in q["timings_ms"].values())
                             + (q["generation"]["latency_ms"] or 0) for q in gen_ok])

    truncated = sum(1 for q in gen_ok if q["generation"].get("finish_reason") == "MAX_TOKENS")
    failed = [{"id": q["id"], "error": q["generation"]["error"]}
              for q in per_q if q.get("generation") and q["generation"]["fallback_used"]]

    return {
        "run": {
            "date": dt.date.today().isoformat(),
            "backend": backend.name, "config": args.config,
            "status": "complete" if complete else "partial",
            "git": git_state(), "gold_set_sha256": gold_hash,
            "generation": {"provider": backend.provider, "model": backend.generation_model,
                           "status": gen_status},
            "judge": {"status": judge_status},
            "notes": [
                "Legacy retrieval pipeline and prompts, with a current Gemini model "
                "(the app's configured gemini-2.0-flash is shut down). See docs/decisions.md A2.",
                "Pages are 1-based PDF page indexes.",
            ],
        },
        "sample_sizes": {
            "questions": len(per_q),
            "answerable": sum(q["answerable"] for q in per_q),
            "unanswerable": sum(not q["answerable"] for q in per_q),
            "generated": len(gen_ok), "judged": len(judged),
        },
        "retrieval": {s: {k: v for k, v in m.items() if k != "ranks"} for s, m in retrieval.items()},
        "generation": {
            "citation_validity": citation,
            "groundedness": grounded,
            "truncated_answers_max_tokens": truncated,
            "failed_generations": failed,
        },
        "refusal": refusal,
        "review_flagging": "not available: the legacy app has no review flagging or "
                           "query log (docs/decisions.md A7)",
        "latency": {"retrieval_stages": stage_lat, "generation": gen_lat, "end_to_end": e2e},
        "tokens_and_cost": {
            "generation": M.token_cost_summary([q["generation"]["usage"] for q in gen_ok],
                                               backend.generation_model),
            "judge": M.token_cost_summary([q["verdict"].get("usage") for q in judged],
                                          judged[0]["verdict"]["model"] if judged else ""),
        },
        "per_question": [{
            "id": q["id"], "doc_key": q["doc_key"], "type": q["type"],
            "answerable": q["answerable"], "gold_pages": q["gold_pages"],
            "first_relevant_rank": {s: retrieval[s]["ranks"][answerable_index(per_q, q)]
                                    if q["answerable"] else None for s in backend.stage_names},
            "stages": {s: [{"chunk_id": c["chunk_id"], "page_start": c["page_start"],
                            "page_end": c["page_end"], "score": c["score"]}
                           for c in q["stages"][s]] for s in backend.stage_names},
            "timings_ms": q["timings_ms"],
            "generation": {k: v for k, v in (q.get("generation") or {}).items() if k != "context"}
            or None,
            "citation_check": (M.citation_check(q["generation"]["answer"],
                                                q["generation"]["num_sources_supplied"])
                               if q in gen_ok else None),
            "verdict": q.get("verdict"),
        } for q in per_q],
    }


def answerable_index(per_q, q) -> int:
    return [x["id"] for x in per_q if x["answerable"]].index(q["id"])


def fmt(v, pct=True):
    if v is None:
        return "n/a"
    if isinstance(v, str):
        return v
    return f"{v * 100:.1f}%" if pct else f"{v:.0f}"


def write_outputs(args, report) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{report['run']['date']}-{report['run']['backend']}-{args.config}"
    (RESULTS_DIR / f"{stem}.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    r, ss = report["run"], report["sample_sizes"]
    lines = [f"# Eval results: {stem}", "",
             f"Status: **{r['status']}** · commit `{r['git']['commit'][:7]}`"
             f"{' (dirty tree)' if r['git']['dirty'] else ''} · generation "
             f"`{r['generation']['model']}` ({r['generation']['provider']}) · "
             f"{r['generation']['status']} · {r['judge']['status']}", "",
             f"Questions: {ss['questions']} ({ss['answerable']} answerable, "
             f"{ss['unanswerable']} unanswerable)", "",
             "## Retrieval (answerable questions)", "",
             "| Stage | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |",
             "|---|---|---|---|---|---|---|"]
    for s, m in report["retrieval"].items():
        lines.append(f"| {s} | {m['n']} | {fmt(m.get('hit@1'))} | {fmt(m.get('hit@3'))} | "
                     f"{fmt(m.get('hit@5'))} | {fmt(m.get('hit@10'))} | "
                     f"{m.get('mrr@10', 0):.3f} |")
    c = report["generation"]["citation_validity"]
    g = report["generation"]["groundedness"]
    rf = report["refusal"]
    lines += ["", "## Generation", "",
              "| Metric | Value | n |", "|---|---|---|",
              f"| Answers with all-valid citations | {fmt(c.get('share_all_valid'))} | {c['n']} |",
              f"| Invented citations (count) | {c.get('invented_citation_count', 'n/a')} | {c['n']} |",
              f"| Answers with no citations | {c.get('answers_without_citations', 'n/a')} | {c['n']} |",
              f"| Claims supported by context | {fmt(g.get('share_claims_supported'))} | "
              f"{g.get('claims', 0)} claims |",
              f"| Fully grounded answers | {fmt(g.get('share_fully_grounded'))} | {g['n']} |",
              f"| Correct refusal rate (unanswerable) | {fmt(rf['correct_refusal_rate'])} | "
              f"{rf['n_unanswerable']} |",
              f"| False refusal rate (answerable) | {fmt(rf['false_refusal_rate'])} | "
              f"{rf['n_answerable']} |",
              f"| Review flagging | {report['review_flagging']} | - |",
              f"| Truncated answers (MAX_TOKENS) | "
              f"{report['generation']['truncated_answers_max_tokens']} | {ss['generated']} |",
              "", "## Latency (ms)", "", "| Stage | n | p50 | p95 | p99 |", "|---|---|---|---|---|"]
    lat = report["latency"]
    rows = list(lat["retrieval_stages"].items()) + [("generation", lat["generation"]),
                                                     ("end_to_end", lat["end_to_end"])]
    for s, m in rows:
        p99 = m["p99_ms"] if isinstance(m["p99_ms"], str) else f"{m['p99_ms']:.0f}"
        lines.append(f"| {s} | {m['n']} | {fmt(m['p50_ms'], False)} | "
                     f"{fmt(m['p95_ms'], False)} | {p99} |")
    t = report["tokens_and_cost"]["generation"]
    if t.get("n"):
        lines += ["", "## Tokens and cost (generation)", "",
                  f"Mean per query: {t['mean_prompt_tokens']:.0f} prompt, "
                  f"{t['mean_output_tokens']:.0f} output, {t['mean_thinking_tokens']:.0f} "
                  f"thinking tokens. Equivalent paid cost "
                  f"${t['equivalent_paid_cost_usd_per_query']:.5f}/query "
                  f"(n={t['n']}). Actual cost on the free tier: $0."]
    (RESULTS_DIR / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote eval/results/{stem}.json and .md")


def maybe_write_human_review(per_q) -> None:
    """Write the review sample once every question is judged; never overwrite grades."""
    if HUMAN_REVIEW_PATH.exists():
        return
    judged = [q for q in per_q if q.get("verdict") and not q["verdict"].get("error")]
    if len(judged) < len(per_q):
        return
    sample = random.Random(HUMAN_REVIEW_SEED).sample(judged, min(HUMAN_REVIEW_N, len(judged)))
    with open(HUMAN_REVIEW_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "context", "answer",
                    "judge_refused", "judge_claims_supported", "judge_claims_total",
                    "owner_refused (TRUE/FALSE)", "owner_fully_grounded (TRUE/FALSE)",
                    "owner_notes"])
        for q in sample:
            v = q["verdict"]
            w.writerow([q["id"], q["question"], q["generation"]["context"],
                        q["generation"]["answer"], v["refused"],
                        sum(c["supported"] for c in v["claims"]), len(v["claims"]), "", "", ""])
    print(f"Wrote {HUMAN_REVIEW_PATH.name}: {len(sample)} answers for you to grade.")


def negative_control(answerable, real, stage_names) -> int:
    shuffled_q = M.derange_within_doc(answerable, seed=0)
    nd = shuffled_q[0]["_not_deranged"] if shuffled_q else 0
    ok = True
    print("Negative control: each question scored against another question's results\n")
    print(f"{'stage':8} {'real MRR@10':>12} {'shuffled':>10}")
    for s in stage_names:
        a = real[s]["mrr@10"]
        b = M.retrieval_metrics(shuffled_q, s)["mrr@10"]
        print(f"{s:8} {a:12.3f} {b:10.3f}")
        if a > 0 and b > 0.5 * a:
            ok = False
    if nd:
        print(f"\n({nd} question(s) are alone in their document and could not be deranged)")
    print("\nPASS: MRR drops sharply" if ok else "\nFAIL: MRR barely moved; the harness "
          "is not measuring retrieval. Fix it before trusting any number.")
    return 0 if ok else 1


def show_question(per_q, qid, stage_names) -> int:
    q = next((x for x in per_q if x["id"] == qid), None)
    if q is None:
        print(f"No question {qid!r}")
        return 1
    print(f"{q['id']} [{q['doc_key']}, {q['type']}] gold pages {q['gold_pages']}\n  {q['question']}")
    for s in stage_names:
        pages = [c["page_start"] for c in q["stages"][s]]
        rank = M.first_relevant_rank(q["stages"][s], q["doc_key"], q["gold_pages"])
        print(f"  {s:7} first relevant rank={rank}  pages in rank order: {pages}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
