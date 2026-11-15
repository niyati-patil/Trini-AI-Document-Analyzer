# eval/ingest_corpus.py
# ──────────────────────────────────────────────────────────────────────────────
# Upsert the evaluation corpus into Pinecone using the legacy app's own ingestion
# code (load_pdfs → chunk_docs(750, 150) → upsert_chunks), so the vectors are
# identical to what the app would create if a user uploaded these files.
#
# Upserts only add or overwrite this corpus's vectors (stable IDs); nothing else in
# the index is touched or deleted.
#
# Run from the repo root:
#     python -m eval.ingest_corpus              # all documents
#     python -m eval.ingest_corpus medpalm      # one document
#     python -m eval.ingest_corpus --dry-run    # parse + chunk only, no upsert
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import argparse
import os
import sys

from eval.corpus import CORPUS, REPO_ROOT, legacy_source, pdf_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("doc_keys", nargs="*", help="subset of doc keys (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="parse and chunk only")
    args = ap.parse_args()

    os.chdir(REPO_ROOT)  # source strings are relative to the repo root, like the app

    from core.loader import get_last_extraction_report, load_pdfs
    from core.splitter import chunk_docs

    keys = args.doc_keys or list(CORPUS)
    for key in keys:
        p = pdf_path(key)
        if not p.exists():
            print(f"[ERROR] {key}: file not found at {p}", file=sys.stderr)
            return 1

        docs = load_pdfs([p])
        report = get_last_extraction_report()
        chunks = chunk_docs(docs, chunk_size=750, chunk_overlap=150)
        empty = sum(1 for c in chunks if not c["content"].strip())
        src = chunks[0]["metadata"]["source"] if chunks else None
        assert src == legacy_source(key), (src, legacy_source(key))

        print(f"{key}: {len(docs)} pages -> {len(chunks)} chunks "
              f"({empty} empty), weak pages={report.get('pdf_pages_text_weak')}, "
              f"ocr_used={report.get('pdf_pages_ocr_used')}, source={src!r}")

        if args.dry_run:
            continue

        from core.embeddings import upsert_chunks
        n = upsert_chunks(chunks)
        print(f"  upserted {n} vectors")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
