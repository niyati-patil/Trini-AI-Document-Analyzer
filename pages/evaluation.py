"""Evaluation page: published results of the retrieval + answer-quality eval."""
import json
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Trini AI — Evaluation", page_icon="📊", layout="wide")

RESULTS_PATH = (
    Path(__file__).resolve().parent.parent / "eval" / "results" / "2026-11-15-legacy-current.json"
)


def pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def num(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def load_results():
    try:
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


with st.sidebar:
    st.page_link("app.py", label="💬 Chat")

st.title("Evaluation")
st.info(
    "These scores measure how accurately Trini finds and cites the right information "
    "on a fixed test set: 4 openly licensed documents and 55 questions written by hand "
    "with known answers. They show how reliable the system is in general. Your own "
    "uploads can't be scored here because there's no answer key for them. To check an "
    "answer, open its cited sources under the reply."
)
data = load_results()
if data is None:
    st.warning(f"Results file not found or unreadable: `{RESULTS_PATH.name}`. Nothing to show yet.")
    st.stop()

run = data.get("run", {})
sizes = data.get("sample_sizes", {})
nq, na, nu = sizes.get("questions"), sizes.get("answerable"), sizes.get("unanswerable")

st.header("How well does Trini AI find the right page?")
st.markdown(
    f"The project owner wrote **{nq} questions by hand** ({na} answerable, {nu} unanswerable) "
    "over 4 openly licensed documents, and marked which page(s) hold each answer. "
    "A retrieved chunk counts as **correct if it comes from a gold page**. "
    "Retrieval is scored on the answerable questions only. "
    f"Run date {run.get('date', '?')}, backend `{run.get('backend', '?')}`, "
    f"config `{run.get('config', '?')}`, commit `{str(run.get('git', {}).get('commit', ''))[:7]}`."
)

# ---- Retrieval table ----
st.subheader("Retrieval, stage by stage")
ret = data.get("retrieval", {})
labels = [
    ("dense", "Dense top 30"),
    ("rerank", "Cross-encoder rerank"),
    ("mmr", "MMR top 5 (final)"),
]
rows = []
for key, label in labels:
    r = ret.get(key)
    if not r:
        continue
    rows.append(
        {
            "Stage": label,
            "n": r.get("n"),
            "Hit@1": pct(r.get("hit@1")),
            "Hit@3": pct(r.get("hit@3")),
            "Hit@5": pct(r.get("hit@5")),
            "Hit@10": pct(r.get("hit@10")),
            "MRR@10": num(r.get("mrr@10")),
        }
    )
st.dataframe(rows, hide_index=True, use_container_width=True)
st.caption(
    "**Hit@k**: share of questions where at least one of the top k chunks comes from a gold page. "
    "**MRR@10**: average of 1 / (rank of the first correct chunk), counting 0 if none in the top 10. "
    "The final MMR stage returns only 5 chunks, so Hit@10 is n/a."
)

dense, rer, mmr = ret.get("dense", {}), ret.get("rerank", {}), ret.get("mmr", {})
if dense and rer and mmr:
    st.info(
        f"**Key finding.** Reranking lifts Hit@1 from {pct(dense.get('hit@1'))} to "
        f"{pct(rer.get('hit@1'))} (n={rer.get('n')}). But the original MMR step re-scored by plain "
        f"similarity and dropped Hit@5 from {pct(rer.get('hit@5'))} to {pct(mmr.get('hit@5'))}, "
        "throwing away much of the reranker's gain. That was fixed; see the before/after below."
    )

# ---- MMR fix: before / after ----
FIX_PATH = RESULTS_PATH.parent / "2026-11-22-legacy-mmr-rerank.json"
try:
    fixed = json.loads(FIX_PATH.read_text(encoding="utf-8")).get("retrieval", {})
except (OSError, ValueError):
    fixed = {}
fmmr = fixed.get("mmr")
if mmr and fmmr:
    st.subheader("Fixing the MMR step")
    st.markdown(
        "MMR first scored relevance by plain similarity, ignoring the reranker. "
        "It now uses the cross-encoder scores (diversity still uses embeddings)."
    )
    st.dataframe(
        [
            {"Final stage (top 5)": label, "n": r.get("n"),
             "Hit@1": pct(r.get("hit@1")), "Hit@3": pct(r.get("hit@3")),
             "Hit@5": pct(r.get("hit@5")), "MRR@10": num(r.get("mrr@10"))}
            for label, r in [("MMR before", mmr), ("MMR after", fmmr), ("Rerank only (30 chunks)", rer)]
        ],
        hide_index=True, use_container_width=True,
    )
    st.caption(
        f"After the fix Hit@5 is {pct(fmmr.get('hit@5'))}, still slightly below rerank alone "
        f"({pct(rer.get('hit@5'))}); at n={fmmr.get('n')} that is a one-question difference."
    )

# ---- Sanity checks ----
st.subheader("Sanity checks")
c1, c2 = st.columns(2)
with c1:
    st.success("**PASS: negative control**")
    st.markdown(
        "Scoring each question against *another* question's results should hurt, and it does. "
        "MRR@10 drops:\n\n"
        "- dense 0.428 → 0.193\n- rerank 0.656 → 0.256\n- MMR 0.375 → 0.145"
    )
with c2:
    st.success("**PASS: fault injection**")
    st.markdown("An answer citing a non-existent source `[9]` was flagged by the citation checker.")

# ---- Answer quality ----
st.subheader("Answer quality")
gen = data.get("generation", {})
ref = data.get("refusal", {})
n_gen = sizes.get("generated")
st.warning(
    f"Partial: n={n_gen} of {nq} answered so far (free-tier quota: 20 requests/day). "
    "Full run in progress."
)
cv, gr = gen.get("citation_validity", {}), gen.get("groundedness", {})
qrows = [
    {"Metric": "Answers with all citations valid", "Value": pct(cv.get("share_all_valid")), "n": f"{cv.get('n')} answers"},
    {"Metric": "Invented citations", "Value": str(cv.get("invented_citation_count")), "n": f"{cv.get('n')} answers"},
    {"Metric": "Answers with no citations", "Value": str(cv.get("answers_without_citations")), "n": f"{cv.get('n')} answers"},
    {"Metric": "Claims supported by context", "Value": pct(gr.get("share_claims_supported")), "n": f"{gr.get('claims')} claims"},
    {"Metric": "Fully grounded answers", "Value": pct(gr.get("share_fully_grounded")), "n": f"{gr.get('n')} answers"},
    {"Metric": "Correct refusal rate (unanswerable)", "Value": pct(ref.get("correct_refusal_rate")) + (" (none answered yet)" if ref.get("correct_refusal_rate") is None else ""), "n": f"{ref.get('n_unanswerable')} questions"},
    {"Metric": "False refusal rate (answerable)", "Value": pct(ref.get("false_refusal_rate")), "n": f"{ref.get('n_answerable')} questions"},
    {"Metric": "Truncated answers (hit output cap)", "Value": str(gen.get("truncated_answers_max_tokens")), "n": f"{n_gen} answers"},
]
st.dataframe(qrows, hide_index=True, use_container_width=True)
judge_model = "gemini-3.6-flash"
st.caption(
    f"Groundedness is judged by an LLM ({judge_model}); judge agreement with human grading "
    "not yet measured. With n=4 these numbers are anecdotes, not estimates."
)
st.caption(
    "Answers in this evaluation come from gemini-3.8-flash. The live demo answers with "
    "gemini-3.5-flash-lite (faster, separate free quota), so demo answers may differ. "
    "Retrieval numbers above do not depend on the answer model."
)
st.caption(f"Review flagging: {data.get('review_flagging', 'not available in this version')}")

# ---- Latency ----
st.subheader("Latency")
st.caption("Measured on a laptop CPU, not the server.")
lat = data.get("latency", {})
lrows = []
for name, v in lat.get("retrieval_stages", {}).items():
    lrows.append({"Stage": name, "n": v.get("n"), "p50 (ms)": round(v["p50_ms"]), "p95 (ms)": round(v["p95_ms"])})
for name in ("generation", "end_to_end"):
    v = lat.get(name)
    if v:
        lrows.append({"Stage": name, "n": v.get("n"), "p50 (ms)": round(v["p50_ms"]), "p95 (ms)": round(v["p95_ms"])})
if lrows:
    st.dataframe(lrows, hide_index=True, use_container_width=True)
    st.caption("p99 is not reported: it needs at least 100 samples.")

# ---- Engineering finding ----
st.subheader("Engineering finding: a timeout that was really a deadline")
st.markdown(
    "The Gemini SDK sends the client timeout to the server as its deadline "
    "(the `X-Server-Timeout` header). With the timeout at 60 s, **every request to the thinking "
    "model failed**, because it takes about 94 s. The timeout was raised to 180 s."
)

# ---- Limitations ----
st.subheader("Limitations")
st.markdown(
    "- Small sample: 55 questions (40 answerable), so differences of a few points are noise.\n"
    "- A single annotator wrote and labelled the gold set.\n"
    "- Relevance is judged at page level, not passage level.\n"
    "- Latency was measured on a laptop CPU, not the deployed server.\n"
    "- Review flagging is not available in this version."
)
