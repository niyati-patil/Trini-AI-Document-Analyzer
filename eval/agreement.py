# eval/agreement.py
# ──────────────────────────────────────────────────────────────────────────────
# Judge validation: compares the owner's grades in eval/human_review.csv with the
# LLM judge's verdicts, on two yes/no questions:
#   refused        : owner_refused        vs judge_refused
#   fully grounded : owner_fully_grounded vs (judge_claims_supported == judge_claims_total)
# Reports percent agreement and Cohen's kappa (agreement corrected for chance).
#
#   python -m eval.agreement
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import csv
import sys
from typing import List, Optional, Tuple

from eval.corpus import REPO_ROOT

REVIEW_PATH = REPO_ROOT / "eval" / "human_review.csv"


def parse_bool(v: str) -> Optional[bool]:
    s = (v or "").strip().lower()
    if s in ("true", "t", "yes", "y", "1"):
        return True
    if s in ("false", "f", "no", "n", "0"):
        return False
    return None


def cohen_kappa(pairs: List[Tuple[bool, bool]]) -> Optional[float]:
    """Cohen's kappa for two raters on a yes/no label. None if undefined."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1.0:
        return None  # both raters gave one constant label; kappa is undefined
    return (po - pe) / (1 - pe)


def main() -> int:
    if not REVIEW_PATH.exists():
        print(f"{REVIEW_PATH} not found. It is written when a run completes.")
        return 1
    rows = list(csv.DictReader(open(REVIEW_PATH, encoding="utf-8-sig")))
    refused, grounded, ungraded = [], [], []
    for r in rows:
        o_ref = parse_bool(r["owner_refused (TRUE/FALSE)"])
        o_gr = parse_bool(r["owner_fully_grounded (TRUE/FALSE)"])
        if o_ref is None or o_gr is None:
            ungraded.append(r["id"])
            continue
        j_ref = parse_bool(r["judge_refused"])
        j_gr = int(r["judge_claims_supported"]) == int(r["judge_claims_total"])
        refused.append((o_ref, j_ref))
        grounded.append((o_gr, j_gr))

    if ungraded:
        print(f"Not graded yet (fill in TRUE/FALSE): {', '.join(ungraded)}")
    n = len(refused)
    print(f"Graded answers: {n}\n")
    for name, pairs in (("refused", refused), ("fully grounded", grounded)):
        if not pairs:
            continue
        agree = sum(a == b for a, b in pairs)
        k = cohen_kappa(pairs)
        disagree = [rows_id for rows_id, (a, b) in zip(
            [r["id"] for r in rows if r["id"] not in ungraded], pairs) if a != b]
        print(f"{name:15} agreement {agree}/{n} ({agree / n:.0%})  "
              f"Cohen's kappa {'undefined (one constant label)' if k is None else f'{k:.2f}'}"
              + (f"  disagreements: {', '.join(disagree)}" if disagree else ""))
    if n < 10:
        print("\nNote: with this few samples, agreement is a rough check, not a precise estimate.")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
