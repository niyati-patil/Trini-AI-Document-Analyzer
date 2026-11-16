# ── Trini AI — Dockerfile (Hugging Face Spaces, Docker SDK) ───────────────────
FROM python:3.11-slim

# ── System dependencies ───────────────────────────────────────────────────────
# tesseract-ocr : OCR fallback for scanned PDFs
# libgl1, libglib2.0-0 : required by PyMuPDF
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ── Non-root user (HF Spaces runs the container as uid 1000) ──────────────────
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/home/user/.cache/torch/sentence_transformers \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

# ── Python dependencies (copied first so the layer is cached) ─────────────────
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Pre-download local models so the first visitor isn't slow ─────────────────
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# ── Application code (.dockerignore keeps .env and local data out) ────────────
# Secrets are supplied at runtime as Space secrets / environment variables.
COPY --chown=user . .

# ── Runtime directories the app writes to (ephemeral on Spaces) ───────────────
RUN mkdir -p .store .tmp_uploads

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
