# LexRAG — Legal Domain-Specific RAG Assistant

A production-oriented **Retrieval-Augmented Generation (RAG)** system for Indian legal research over the **Bharatiya Nyaya Sanhita, 2023 (BNS)**, **Bharatiya Sakshya Adhiniyam, 2023 (BSA)**, and the **Constitution of India**.

LexRAG combines structure-aware legal document parsing, parent-child semantic chunking, hybrid search (dense vector + BM25 with Reciprocal Rank Fusion), and citation-grounded LLM responses streamed over Server-Sent Events (SSE).

---

## Key Features

- **Structure-Aware Legal Ingestion**: Parses statutory hierarchy (`Act → Part → Chapter → Section / Article / Schedule`) while preserving page ranges, clauses, and cross-references, with automatic OCR fallback (`pytesseract`) for scanned PDF pages.
- **Hierarchical (Parent-Child) + Semantic Chunking**: Indexes granular child chunks for high-precision matching while expanding to full Section/Article parent context for LLM generation.
- **Hybrid Retrieval + RRF**: Combines ChromaDB dense vector search (`sentence-transformers/paraphrase-multilingual-mpnet-base-v2`, 768-dim) with `BM25Okapi` keyword search using Reciprocal Rank Fusion (RRF), metadata filtering, and exact citation boosting.
- **Legal Query Signal Detection**: Regex-based analyzer extracts section numbers, article numbers, acts, chapters, and page references from natural language queries.
- **Grounded Streaming Responses**: Powered by Groq LLM (`langchain-groq`) with conversation history contextualization, strict context-grounding prompts, and real-time SSE token streaming.
- **Interactive Research Console**: Responsive web UI (`frontend/`) with streaming answers, expandable source citations, retrieval score breakdowns (RRF, Vector, BM25), Act/Section/Article filters, and chat history.
- **Incremental Ingestion**: Manifest-based tracking (`data/processed/ingestion_manifest.json`) prevents redundant embedding generation.

---

## System Architecture

```mermaid
flowchart LR
    PDFs["Legal PDFs (data/raw/)"] --> Extract["PDF Extractor + OCR Fallback"]
    Extract --> Clean["Cleaner & Deduplicator"]
    Clean --> Parse["Hierarchy Parser (Act/Part/Chapter/Section)"]
    Parse --> Chunk["Parent-Child & Semantic Chunker"]
    Chunk --> Chroma["ChromaDB Vector Store (Child Chunks)"]
    Chunk --> BM25["BM25Okapi Index (Child Chunks)"]
    Chunk --> Parents["Parent Store (JSON)"]

    Query["User Query + Filters"] --> Regex["Legal Regex Signal Extractor"]
    Query --> Contextualize["History Contextualizer (Groq)"]
    Regex --> Hybrid["Hybrid Retriever (Vector + BM25 + RRF)"]
    Contextualize --> Hybrid
    Chroma --> Hybrid
    BM25 --> Hybrid
    Hybrid --> Expand["Parent Context Expansion"]
    Expand --> LLM["Groq LLM (Grounded Answer + SSE Stream)"]
```

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| **LLM Orchestration** | LangChain (`langchain-groq`, `langchain-huggingface`, `langchain-chroma`), Groq API |
| **Embeddings** | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim) |
| **Vector Store** | ChromaDB (persistent local storage) |
| **Keyword Search** | `rank-bm25` (`BM25Okapi`) |
| **PDF & OCR** | PyMuPDF (`pymupdf`), `pytesseract`, Pillow |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript (SSE streaming client) |
| **Testing** | Pytest, HTTPX |

---

## Installation Instructions

### 1. Clone the Repository
```bash
git clone <your-github-repo-url>
cd rag_practice
```

### 2. Create a Virtual Environment & Install Dependencies
Using `uv` (recommended) or standard `venv`:
```bash
# Using uv
uv venv .venv --python 3.12
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux/macOS
uv pip install -r requirements.txt
```

```bash
# Or using standard python venv
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux/macOS
pip install -r requirements.txt
```

### 3. Add Source Legal Documents
Place your legal PDFs (e.g., `BNS2023.pdf`, `bsa2023.pdf`, `Constitution.pdf`) inside `data/raw/`.

---

## Environment Variable Setup

Copy `.env.example` to `.env` and configure your local environment variables (never commit `.env`):

```bash
cp .env.example .env
```

Obtain a Groq API key from the [Groq Console](https://console.groq.com/keys) and set `GROQ_API_KEY` in `.env`. All other variables are optional and fall back to the defaults defined in `app/config.py`:

| Variable | Description | Default in `app/config.py` |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | Groq API key (**required** for LLM queries) | `""` |
| `GROQ_MODEL` | Groq model identifier | `llama-3.3-70b-versatile` |
| `GROQ_TEMPERATURE` | Sampling temperature | `0.1` |
| `GROQ_MAX_TOKENS` | Max response tokens | `2048` |
| `EMBEDDING_MODEL` | HuggingFace embedding model | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` |
| `EMBEDDING_DEVICE` | Inference device (`cpu` or `cuda`) | `cpu` |
| `RAW_DATA_DIR` | Directory containing input PDFs | `data/raw` |
| `PROCESSED_DATA_DIR` | Directory for parent chunks, BM25 & manifest | `data/processed` |
| `CHROMA_PERSIST_DIR` | Persistent ChromaDB directory | `vectorstore` |
| `CHROMA_COLLECTION_NAME` | ChromaDB collection name | `legal_child_chunks` |
| `DEFAULT_TOP_K` | Default retrieved chunks | `6` |
| `SIMILARITY_THRESHOLD` | Minimum similarity score | `0.20` |
| `RRF_K` | RRF smoothing constant | `60` |
| `BM25_WEIGHT` | BM25 weight in hybrid fusion | `0.45` |
| `VECTOR_WEIGHT` | Vector search weight in hybrid fusion | `0.55` |
| `CHILD_CHUNK_SIZE` | Target child chunk size (characters) | `650` |
| `CHILD_CHUNK_OVERLAP` | Overlap between child chunks | `120` |
| `PARENT_CHUNK_MAX_SIZE` | Max parent chunk size (characters) | `2600` |
| `SEMANTIC_SIMILARITY_THRESHOLD` | Sentence boundary cosine threshold | `0.72` |
| `APP_HOST` | Server bind host | `127.0.0.1` |
| `APP_PORT` | Server bind port | `8000` |

---

## How to Run the Application

### 1. Run Document Ingestion
Build the ChromaDB vector store, parent chunk store, and BM25 index from PDFs in `data/raw/`:
```bash
python scripts/ingest.py
```
To force a full rebuild from scratch:
```bash
python scripts/ingest.py --force
```

### 2. Start the FastAPI Server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser to use the LexRAG console, or **http://127.0.0.1:8000/docs** for interactive OpenAPI documentation.

### 3. Run Tests
```bash
pytest -v
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the LexRAG frontend UI (`frontend/index.html`) |
| `GET` | `/api/health` | Returns service status, model info, and indexed chunk/document counts |
| `GET` | `/api/documents` | Lists indexed legal documents with act names, chapter counts, and page counts |
| `POST` | `/api/ingest` | Triggers incremental or forced (`{"force_rebuild": true}`) document ingestion |
| `POST` | `/api/query` | Runs hybrid retrieval + grounded LLM generation and returns JSON with citations |
| `POST` | `/api/query/stream` | Streams metadata, LLM tokens, and latency over Server-Sent Events (`text/event-stream`) |

---

## Example Legal Queries

- *"What is the punishment for murder under Section 103 of BNS 2023?"*
- *"Explain the admissibility of electronic records under Section 63 of the Bharatiya Sakshya Adhiniyam, 2023."*
- *"What fundamental rights are guaranteed under Article 21 of the Constitution of India?"*
- *"Compare culpable homicide and murder under BNS Sections 100 and 101."*
- *"Under what circumstances is a confession to a police officer admissible under BSA 2023?"*

---

## Screenshots

> Add screenshots of the LexRAG research console here (e.g., `docs/screenshots/chat-ui.png`, `docs/screenshots/citations.png`).

---

## Project Folder Structure

```text
rag_practice/
├── app/
│   ├── __init__.py
│   ├── config.py                  # Pydantic Settings configuration (.env loader)
│   ├── main.py                    # FastAPI app entrypoint & static frontend mount
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py              # REST & SSE endpoints (/api/health, /api/query, etc.)
│   │   └── schemas.py             # Request/response Pydantic models
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunker.py             # Hierarchical parent-child & semantic chunker
│   │   ├── cleaner.py             # Unicode normalization, noise removal, deduplication
│   │   ├── hierarchy_parser.py    # Legal structure parser (Act/Part/Chapter/Section)
│   │   ├── pdf_extractor.py       # PyMuPDF text extraction with Tesseract OCR fallback
│   │   └── pipeline.py            # Incremental manifest-based ingestion pipeline
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── groq_client.py         # Groq LLM client (contextualization & streaming)
│   │   └── prompts.py             # Grounded legal system & QA prompts
│   └── retrieval/
│       ├── __init__.py
│       ├── bm25_index.py          # Persistent BM25Okapi keyword index
│       ├── embeddings.py          # Multilingual sentence-transformer embeddings
│       ├── hybrid_retriever.py    # Hybrid Vector + BM25 + RRF + parent expansion
│       ├── legal_regex.py         # Regex-based legal citation & signal extractor
│       └── vector_store.py        # Persistent ChromaDB vector store wrapper
├── data/
│   ├── processed/                 # Generated parent chunks, BM25 index, manifest (gitignored)
│   └── raw/                       # Place source legal PDFs here (gitignored)
├── frontend/
│   ├── app.js                     # SSE streaming client & UI state
│   ├── index.html                 # Legal research console markup
│   └── styles.css                 # Console styling
├── scripts/
│   └── ingest.py                  # CLI script for document ingestion
├── tests/
│   ├── test_api.py                # FastAPI endpoint tests
│   ├── test_ingestion.py          # Ingestion & parser tests
│   └── test_retrieval.py          # Hybrid retrieval & regex tests
├── vectorstore/                   # Persistent ChromaDB files (gitignored)
├── .env.example                   # Environment variable template (safe to commit)
├── .gitignore                     # Git exclusion rules
├── README.md                      # Project documentation
└── requirements.txt               # Python dependencies
```
