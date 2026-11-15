# eval/label_helper.py
# ──────────────────────────────────────────────────────────────────────────────
# Helps the owner write gold labels by showing exactly the text the pipeline
# extracts from each PDF page. It never suggests questions, answers, or labels.
#
# Page numbers here are 1-based PDF page indexes (what a PDF viewer's toolbar
# shows), the same convention gold_pages uses.
#
#   python -m eval.label_helper docs                      # list doc keys + page counts
#   python -m eval.label_helper page medpalm 4            # print page 4's extracted text
#   python -m eval.label_helper find medpalm "MedQA"      # pages containing a keyword
#   python -m eval.label_helper check                     # validate eval/gold_set.json
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from functools import lru_cache
from typing import List

from eval.corpus import CORPUS, REPO_ROOT, pdf_path

GOLD_PATH = REPO_ROOT / "eval" / "gold_set.json"
TYPES_ANSWERABLE = {"factual", "numeric", "definition", "multihop", "reasoning", "technical"}
TYPES_UNANSWERABLE = {"absent", "out_of_domain", "keyword_trap"}


@lru_cache(maxsize=None)
def page_texts(doc_key: str) -> List[str]:
    """Extracted text per page, via the same loader the pipeline uses."""
    from core.loader import load_pdfs
    os.chdir(REPO_ROOT)
    return [d.content for d in load_pdfs([pdf_path(doc_key)])]


def cmd_docs(_args) -> int:
    for key, info in CORPUS.items():
        n = len(page_texts(key)) if pdf_path(key).exists() else "missing file"
        print(f"{key:18} {n!s:>4} pages  {info['title']}")
    return 0


def cmd_page(args) -> int:
    pages = page_texts(args.doc_key)
    if not 1 <= args.page <= len(pages):
        print(f"Page must be 1..{len(pages)}", file=sys.stderr)
        return 1
    text = pages[args.page - 1]
    print(f"===== {args.doc_key}  page {args.page} of {len(pages)}  "
          f"({len(text)} chars) =====")
    print(text if text.strip() else "[no extractable text on this page: "
          "do not use it as a gold page]")
    return 0


def cmd_find(args) -> int:
    pages = page_texts(args.doc_key)
    pat = re.compile(re.escape(args.keyword), re.IGNORECASE)
    total = 0
    for i, text in enumerate(pages, start=1):
        hits = list(pat.finditer(text))
        if not hits:
            continue
        total += len(hits)
        m = hits[0]
        lo, hi = max(0, m.start() - 60), min(len(text), m.end() + 60)
        snippet = text[lo:hi].replace("\n", " ")
        print(f"page {i:>3}: {len(hits)} match(es)  …{snippet}…")
    if not total:
        print("No matches.")
    return 0


def validate_gold(entries) -> List[str]:
    """Return a list of problems with the gold set (empty list = valid)."""
    problems: List[str] = []
    seen = set()
    for n, e in enumerate(entries):
        where = f"entry {n} ({e.get('id', '?')})"
        for field in ("id", "question", "doc_key", "gold_pages", "type", "answerable"):
            if field not in e:
                problems.append(f"{where}: missing '{field}'")
        if any(f not in e for f in ("id", "doc_key", "gold_pages", "type", "answerable")):
            continue
        if e["id"] in seen:
            problems.append(f"{where}: duplicate id")
        seen.add(e["id"])
        if e["doc_key"] not in CORPUS:
            problems.append(f"{where}: unknown doc_key {e['doc_key']!r}")
            continue
        if not str(e.get("question", "")).strip():
            problems.append(f"{where}: empty question")
        if e["answerable"]:
            if e["type"] not in TYPES_ANSWERABLE:
                problems.append(f"{where}: answerable but type {e['type']!r}")
            if not e["gold_pages"]:
                problems.append(f"{where}: answerable but gold_pages is empty")
            if e["type"] == "multihop" and len(set(e["gold_pages"])) < 2:
                problems.append(f"{where}: multihop needs at least 2 gold pages")
            pages = page_texts(e["doc_key"])
            for p in e["gold_pages"]:
                if not isinstance(p, int) or not 1 <= p <= len(pages):
                    problems.append(f"{where}: gold page {p!r} out of range 1..{len(pages)}")
                elif not pages[p - 1].strip():
                    problems.append(f"{where}: gold page {p} has no extractable text")
        else:
            if e["type"] not in TYPES_UNANSWERABLE:
                problems.append(f"{where}: unanswerable but type {e['type']!r}")
            if e["gold_pages"]:
                problems.append(f"{where}: unanswerable must have gold_pages: []")
    return problems


def cmd_check(_args) -> int:
    if not GOLD_PATH.exists():
        print(f"{GOLD_PATH} not found.", file=sys.stderr)
        return 1
    entries = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    problems = validate_gold(entries)
    ans = [e for e in entries if e.get("answerable")]
    print(f"{len(entries)} questions: {len(ans)} answerable, "
          f"{len(entries) - len(ans)} unanswerable")
    for key in CORPUS:
        print(f"  {key:18} {sum(1 for e in entries if e.get('doc_key') == key)}")
    by_type = {}
    for e in entries:
        by_type[e.get("type")] = by_type.get(e.get("type"), 0) + 1
    print("  by type:", by_type)
    if len(ans) < 20 or len(entries) - len(ans) < 10:
        print("  note: below the minimum (20 answerable, 10 unanswerable)")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
        return 1
    print("\nGold set is valid.")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Gold-set labeling helper (read-only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("docs").set_defaults(fn=cmd_docs)
    p = sub.add_parser("page"); p.add_argument("doc_key", choices=sorted(CORPUS))
    p.add_argument("page", type=int); p.set_defaults(fn=cmd_page)
    f = sub.add_parser("find"); f.add_argument("doc_key", choices=sorted(CORPUS))
    f.add_argument("keyword"); f.set_defaults(fn=cmd_find)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
