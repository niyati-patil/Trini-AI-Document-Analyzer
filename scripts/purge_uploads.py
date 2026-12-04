"""Delete expired per-upload Pinecone namespaces (see docs/decisions.md A12).

Run from anywhere: python scripts/purge_uploads.py
Needs PINECONE_API_KEY (and optionally PINECONE_INDEX_NAME) in the environment or .env.
Only core/upload_store.py is imported, so no ML dependencies are required.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from core.upload_store import purge_expired_uploads  # noqa: E402

if __name__ == "__main__":
    n = purge_expired_uploads()
    print(f"Purged {n} expired upload namespace(s).")
