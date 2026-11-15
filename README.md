# 🤖 Trini AI — Intelligent Document Analyzer

> A Retrieval-Augmented Generation (RAG) app that answers questions about your documents in plain English, explained as if you're 15, with numbered citations back to the source pages.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)](https://streamlit.io)
[![Pinecone](https://img.shields.io/badge/VectorDB-Pinecone-green)](https://pinecone.io)
[![Gemini](https://img.shields.io/badge/LLM-Gemini%202.0%20Flash-orange)](https://cloud.google.com/vertex-ai)
[![Cloud Run](https://img.shields.io/badge/Deployed-Google%20Cloud%20Run-blue)](https://cloud.google.com/run)

**Live demo:** <https://trini-ai-330544738472.us-east4.run.app>

---

## 📌 Why Trini?

Many LLM document tools make up facts or don't say where an answer came from. Trini only answers from text it retrieved from your document. It cites every specific fact as `[1]`, `[2]`, … and each number points to a file and page. If the document doesn't contain the answer, Trini says so instead of guessing.

---

## ✨ Features

- **Chat interface.** Upload a document with the ➕ button and ask follow-up questions in a chat thread. Each answer comes with expandable source citations.
- **Block-level PDF parsing.** A PyMuPDF parser reads text blocks in reading order (top to bottom, left to right) and strips repeated headers and footers.
- **OCR fallback.** Pages with little or no extractable text are run through Tesseract OCR automatically.
- **Token-aware chunking.** `tiktoken` (`cl100k_base`) splits text into 750-token chunks with a 150-token overlap.
- **Persistent vector storage.** Chunks are embedded with `all-MiniLM-L6-v2` (384 dimensions) and upserted into Pinecone. Vector IDs are stable, so re-uploading a file overwrites its vectors instead of duplicating them.
- **Document-scoped search.** Queries are filtered to the document you're currently chatting about, so older uploads in the same index don't leak into answers.
- **Two-stage retrieval.** Pinecone returns 30 candidates, a cross-encoder (`ms-marco-MiniLM-L-6-v2`) reranks them, and Maximal Marginal Relevance (MMR, λ = 0.7) picks the 5 most relevant and diverse chunks.
- **Grounded generation.** Gemini 2.0 Flash on Vertex AI writes the answer at temperature 0.2, following a citation-enforcing prompt.
- **Graceful degradation.** If Gemini is unreachable (for example, local dev without GCP credentials), Trini still shows the most relevant raw excerpts with their citations.
- **Developer console.** A second page (`pages/debug.py`) shows every pipeline step: extraction report, chunk previews, a chunk-boundary audit, adjustable retrieval settings, and a Pinecone connection check.

---

## 🏗️ Architecture

```
Upload (PDF / DOCX / TXT)
      ↓
core/loader.py     PyMuPDF block parser  (+ Tesseract OCR for weak pages)
      ↓
core/splitter.py   tiktoken chunker  (750 tokens, 150 overlap)
      ↓
core/embeddings.py all-MiniLM-L6-v2 → 384-dim vectors → Pinecone upsert
      ↓
   ── user asks a question ──
      ↓
core/embeddings.py Pinecone query  (top 30, filtered to current document)
      ↓
core/reranker.py   Cross-encoder rerank
      ↓
core/embeddings.py MMR diversity filter  (top 5, λ = 0.7)
      ↓
core/rag.py        Gemini 2.0 Flash on Vertex AI  →  ELI15 answer with [1][2] citations
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Frontend | Streamlit (multipage) |
| LLM | Google Vertex AI: Gemini 2.0 Flash |
| Vector database | Pinecone (384-dim, cosine) |
| Embeddings | SentenceTransformers: `all-MiniLM-L6-v2` |
| Reranker | Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Parsing | PyMuPDF, Tesseract OCR, python-docx, python-pptx, pandas/openpyxl |
| Chunking | tiktoken (`cl100k_base`) |
| Deployment | Docker on Google Cloud Run |

---

## 📄 Supported Inputs

| Interface | Formats |
|---|---|
| Main chat (`app.py`) | PDF, DOCX, TXT |
| Developer console (`pages/debug.py`) | PDF, DOCX, TXT, PPTX, XLSX, and web URLs |

Uploads are capped at **32 MB** (`.streamlit/config.toml`), which matches the Cloud Run request limit.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- A [Pinecone](https://www.pinecone.io/) account and API key
- A Google Cloud project with the **Vertex AI API** enabled
- The [`gcloud` CLI](https://cloud.google.com/sdk/docs/install)
- **Tesseract OCR** installed system-wide, which is only needed for scanned PDFs:
  - Windows: [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) (add it to `PATH`)
  - macOS: `brew install tesseract`
  - Debian/Ubuntu: `sudo apt install tesseract-ocr`
- Docker (optional, for testing the container locally)

### 1. Create the Pinecone index

Create a **serverless** index in the Pinecone console with these settings:

| Setting | Value |
|---|---|
| Name | `trini-ai` (or whatever you set in `PINECONE_INDEX_NAME`) |
| Dimensions | **384** (must match `all-MiniLM-L6-v2`) |
| Metric | **cosine** |

### 2. Install

```bash
git clone https://github.com/niyatidpatil/Trini-AI-Document-Analyzer.git
cd Trini-AI-Document-Analyzer

python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

The first run downloads the embedding and reranker models from Hugging Face, which takes a few hundred MB.

### 3. Configure

```bash
cp .env.example .env
```

Then fill in `.env`. It's loaded automatically by `python-dotenv` in local development.

| Variable | Required | Default | Description |
|---|---|---|---|
| `PINECONE_API_KEY` | ✅ | (none) | Your Pinecone API key |
| `PINECONE_INDEX_NAME` | | `trini-ai` | Pinecone index to read and write |
| `GCP_PROJECT` | ✅ | `genai-chatsearch` | Your GCP project ID |
| `GCP_REGION` | | `us-east4` | Vertex AI region |
| `GEMINI_MODEL` | | `gemini-2.0-flash` | Gemini model name |
| `EMBEDDING_MODEL` | | `all-MiniLM-L6-v2` | SentenceTransformer model. If you change it, the index dimension must match. |

### 4. Authenticate with Google Cloud

```bash
gcloud auth application-default login
```

If this step is skipped, the app still runs, but answers fall back to raw excerpts instead of Gemini explanations.

### 5. Run

```bash
streamlit run app.py
```

Open <http://localhost:8501>, click ➕ to upload a document, and start asking questions. The developer console is linked from the sidebar.

### Troubleshooting

- **`PINECONE_API_KEY is not set`.** Check that `.env` exists in the project root, or that the variable is set in your shell or Cloud Run.
- **Pinecone dimension mismatch.** The index must be 384-dimensional. Use the developer console's **Verify Pinecone Connection** button to check it.
- **Gemini errors or "AI explanation is unavailable".** Re-run `gcloud auth application-default login` and confirm Vertex AI is enabled. `find_working_region.py` checks several regions and reports which one can reach the model:
  ```bash
  python find_working_region.py
  ```
- **Scanned PDFs return no text.** Tesseract isn't installed or isn't on `PATH`.

---

## ☁️ Deployment (Google Cloud Run)

The `Dockerfile` builds a `python:3.11-slim` image with Tesseract installed and starts Streamlit on Cloud Run's `$PORT`.

```bash
gcloud run deploy trini-ai \
  --source . \
  --region us-east4 \
  --project YOUR_GCP_PROJECT \
  --allow-unauthenticated \
  --memory 2Gi \
  --set-env-vars PINECONE_INDEX_NAME=trini-ai,GCP_PROJECT=YOUR_GCP_PROJECT,GCP_REGION=us-east4,GEMINI_MODEL=gemini-2.0-flash \
  --set-secrets PINECONE_API_KEY=pinecone-api-key:latest
```

- Store the Pinecone key in **Secret Manager** (shown above) instead of a plain env var.
- Give the Cloud Run service account the **Vertex AI User** role. On Cloud Run, credentials come from the service account automatically.
- The local `.store/` and `.tmp_uploads/` folders are ephemeral on Cloud Run. That's fine because Pinecone holds the persistent vectors.

To test the container locally:

```bash
docker build -t trini-ai .
docker run -p 8080:8080 -e PORT=8080 --env-file .env trini-ai
```

---

## 📁 Project Structure

```
Trini-AI-Document-Analyzer/
├── app.py                  # Main chat UI (upload → index → chat with citations)
├── pages/
│   └── debug.py            # Developer console: step-by-step pipeline view
├── core/
│   ├── loader.py           # PyMuPDF block parser, OCR fallback, DOCX/PPTX/XLSX/TXT/URL loaders
│   ├── splitter.py         # Token-aware chunking (tiktoken)
│   ├── embeddings.py       # SentenceTransformer embeddings, Pinecone upsert/search, MMR
│   ├── reranker.py         # Cross-encoder reranking
│   └── rag.py              # Gemini prompting, context building, no-LLM fallback
├── find_working_region.py  # Helper: finds a Vertex AI region/model that responds
├── .streamlit/config.toml  # Streamlit server settings (32 MB upload limit)
├── .env.example            # Template for local environment variables
├── Dockerfile              # Cloud Run container image
├── .gcloudignore
└── requirements.txt        # Pinned dependencies
```

---

## 🔒 Security Notes

- Secrets are read from environment variables only. `.env` is git-ignored.
- In production, put secrets in Secret Manager or Cloud Run environment variables, never in the image.
- All uploaded documents share one Pinecone index. Searches are filtered to the active document, but there's no per-user isolation. Don't upload sensitive documents to a public deployment.
