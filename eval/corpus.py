# eval/corpus.py
# ──────────────────────────────────────────────────────────────────────────────
# Machine-readable corpus registry. eval/corpus.md is the human-readable record
# (licenses, sources, dates checked); keep the two in sync.
#
# The gold set and all eval code refer to documents by `doc_key` only.
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parent.parent

# Same folder the legacy app writes uploads to (app.py: TMP_DIR).
UPLOAD_DIR = Path(".tmp_uploads")

CORPUS: Dict[str, Dict[str, str]] = {
    "medpalm": {
        "file": "medpalm.pdf",
        "title": "Large language models encode clinical knowledge",
        "source_url": "https://www.nature.com/articles/s41586-023-06291-2",
        "license": "CC BY 4.0",
    },
    "fed-fsr-2025-11": {
        "file": "fed-fsr-2025-11.pdf",
        "title": "Financial Stability Report, November 2025 (Federal Reserve Board)",
        "source_url": "https://www.federalreserve.gov/publications/files/financial-stability-report-20251107.pdf",
        "license": "Public domain (US Federal Reserve Board)",
    },
    "finllm-overview": {
        "file": "finllm-overview.pdf",
        "title": "Revolutionizing Finance with LLMs: An Overview of Applications and Insights",
        "source_url": "https://arxiv.org/abs/2401.11641",
        "license": "CC BY 4.0",
    },
    "cdc-mmwr-glp1": {
        "file": "cdc-mmwr-glp1.pdf",
        "title": "Use of GLP-1 Medications and Modified Medication Use Among Adults — United States, 2025 (CDC MMWR)",
        "source_url": "https://www.cdc.gov/mmwr/volumes/75/wr/mm7544a1.htm",
        "license": "Public domain (CDC MMWR)",
    },
}


def pdf_path(doc_key: str) -> Path:
    """Path relative to the repo root, built exactly the way app.py builds it."""
    if doc_key not in CORPUS:
        raise KeyError(f"Unknown doc_key {doc_key!r}. Known: {sorted(CORPUS)}")
    return UPLOAD_DIR / CORPUS[doc_key]["file"]


def legacy_source(doc_key: str) -> str:
    """
    The exact Pinecone "source" metadata string the legacy app stores:
    str(Path(".tmp_uploads") / filename). On Windows: ".tmp_uploads\\medpalm.pdf".
    """
    return str(pdf_path(doc_key))
