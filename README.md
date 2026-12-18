# Hybrid RAG with Re-ranking

A modular, production-minded **Retrieval-Augmented Generation (RAG)** system built for clarity, reproducibility, and multi-PC portability. It combines **Qdrant dense vector search** and **BM25 sparse keyword search**, fuses both rankings using **Reciprocal Rank Fusion (RRF)**, refines candidates with a **Cross-Encoder reranker**, and generates **grounded answers with inline source citations**.

---

## 1. System Architecture

```text
  [PDF / DOCX / TXT]
          │
          ▼
   DocumentLoader & TextChunker (chunk_size=600, overlap=120, deterministic chunk_id)
          ├─────────────────────────────────────────┐
          ▼                                         ▼
  DenseEmbedder (all-MiniLM-L6-v2)           BM25Store (rank-bm25)
          │                                         │
          ▼                                         ▼
   Qdrant Vector DB (Docker)                 Local BM25 Index (.pkl)
          │                                         │
          └──────────────► Query Time ◄─────────────┘
                   │                         │
                   ▼                         ▼
         SemanticRetriever (Top-K)    BM25Retriever (Top-K)
                   │                         │
                   └────────┬────────────────┘
                            ▼
              Reciprocal Rank Fusion (RRF, k=60)
                            │
                            ▼
       CrossEncoderReranker (ms-marco-MiniLM-L-6-v2)
                            │
                            ▼
         PromptBuilder + LLMClient (Gemini / OpenAI / Dev Fallback)
                            │
                            ▼
           Grounded Answer + [Source 1..K] Citations
```

---

## 2. Student Learning & Interview Guide

If you are explaining this project in a technical interview, here is how every component works and *why* each architectural decision was made:

### Why Hybrid Search instead of Vector Search alone?
- **Dense Semantic Search (`Qdrant` + `all-MiniLM-L6-v2`)**: Maps text into 384-dimensional vectors where semantically similar phrases lie close together (cosine similarity). Great for paraphrased questions (*"How do I stop model hallucinations?"* matches *"grounding outputs in external documents"*). Weak on exact IDs, error codes (`ERR-BM25-409`), product SKUs, or rare acronyms.
- **Sparse Keyword Search (`BM25Okapi`)**: Probabilistic keyword matching with **term-frequency saturation** ($k_1$), **document length normalization** ($b$), and **Inverse Document Frequency (IDF)**. Excels at exact lexical matches (`QDRANT_COLLECTION`, `RRF_K=60`, `HNSW`).
- Combining both gives high recall across both conceptual queries and exact-term queries.

### Why Chunking & Overlap?
- Embedding models have hard token limits (`all-MiniLM-L6-v2` truncates past 256 WordPiece tokens).
- Chunking keeps each vector focused on a single concept instead of averaging a 20-page PDF into one diluted vector.
- Overlap (`120` chars) prevents answers that span sentence boundaries from being split in half.
- Both Qdrant and BM25 store the **exact same `chunk_id` and `doc_id`** so rankings align 1-to-1.

### Why Qdrant?
- Qdrant is a dedicated Rust vector database using **HNSW (Hierarchical Navigable Small World)** graphs for fast Approximate Nearest Neighbor (ANN) search.
- Unlike raw in-memory vector arrays, Qdrant persists vectors + JSON payloads across restarts, supports metadata payload filtering (`doc_id`), and cleanly deletes or updates points without rebuilding the whole vector store.
- Because Qdrant requires integer or UUID point IDs, `src/storage/qdrant_store.py` deterministically hashes our canonical `chunk_id` into a `UUIDv5` while storing the readable `chunk_id` inside the payload.

### Why Reciprocal Rank Fusion (RRF)?
- You **cannot** add raw cosine similarity (`0.0–1.0`) to raw BM25 scores (`0.0–30.0+`) because their scales are incompatible and shift per query.
- RRF converts each list into rank positions and sums:
  $$\text{RRF}(d) = \sum_{r \in \{\text{semantic}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}$$
  where `k = 60` dampens top-1 dominance and rewards chunks ranked highly by **both** retrievers.

### Bi-Encoder vs. Cross-Encoder Reranking
- **Stage 1 — Bi-Encoder (`all-MiniLM-L6-v2`)**: Encodes query and chunks *separately*. Super fast because document vectors are pre-computed at ingestion time, but lacks token-to-token attention between the query and passage.
- **Stage 2 — Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)**: Concatenates `[CLS] query [SEP] chunk [SEP]` and runs full cross-attention jointly across every query and passage token. Too slow to run on an entire corpus, so we run it **only** on the top `15` RRF candidates and keep the final top `5`.

### Grounded Generation & Honesty
- `PromptBuilder` attaches `[Source 1]`, `[Source 2]`, etc. with filename, page number, and `chunk_id`.
- The system instruction forbids using outside memory and instructs the model to state `"The requested information was not found in the indexed documents."` when evidence is missing.
- If no API key is configured, `LLMClient` switches to a clearly labelled **Development Fallback** that displays the retrieved evidence without pretending an LLM synthesized it.

---

## 3. Project Structure

```text
.
├── app.py                        # Streamlit UI (Dashboard, Ingestion, Q&A Inspector)
├── src/
│   ├── config.py                 # Env-driven Settings & RetrievalConfig dataclasses
│   ├── models.py                 # Shared domain dataclasses (Chunk, SearchResult, etc.)
│   ├── pipeline.py               # End-to-end HybridRAGPipeline orchestrator
│   ├── ingestion/
│   │   ├── document_loader.py    # PDF (PyMuPDF), DOCX, TXT validation & cleaning
│   │   └── chunker.py            # Boundary-aware overlapping text chunker
│   ├── embeddings/
│   │   └── embedder.py           # SentenceTransformer dense embedder (CPU/CUDA auto)
│   ├── storage/
│   │   ├── qdrant_store.py       # Qdrant client (query_points, filters, deletion)
│   │   ├── bm25_store.py         # Persisted BM25Okapi store (.pkl)
│   │   └── doc_registry.py       # Persisted document registry (documents.json)
│   ├── retrieval/
│   │   ├── semantic_search.py    # Qdrant semantic retriever
│   │   ├── bm25_search.py        # BM25 keyword retriever
│   │   ├── fusion.py             # Reciprocal Rank Fusion (RRF)
│   │   └── hybrid_search.py      # Runs semantic + BM25 + RRF
│   ├── reranking/
│   │   └── reranker.py           # Cross-Encoder reranker (ms-marco-MiniLM-L-6-v2)
│   └── generation/
│       ├── prompt_builder.py     # Grounded citation prompt formatter
│       └── llm_client.py         # Gemini / OpenAI adapter + Development Fallback
├── evaluation/
│   ├── evaluate.py               # Computes Recall@K, MRR@K, NDCG@K across 4 modes
│   └── sample_dataset.json       # Reproducible benchmark corpus & queries
├── tests/                        # Unit & integration pytest suite
├── Dockerfile
├── docker-compose.yml            # Multi-container setup (app + qdrant + volumes)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 4. Quick Start (Multi-PC Portable via Docker Compose)

Every computer runs its own independent Streamlit app, Qdrant vector database, uploaded documents, BM25 index, and model cache via Docker volumes.

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows/macOS) or Docker Engine + Compose plugin (Linux)
- Internet access on **first run** to download:
  - `qdrant/qdrant:latest` Docker image
  - `sentence-transformers/all-MiniLM-L6-v2` (~90 MB)
  - `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80 MB)
  *(Once downloaded, models are cached inside the persistent `hf_model_cache` Docker volume.)*

### Step 1: Clone & Configure Environment
```bash
git clone <your-repo-url>
cd "Hybrid RAG"
cp .env.example .env   # On Windows PowerShell: Copy-Item .env.example .env
```

Edit `.env` to add your preferred LLM API key (optional — if omitted, the app runs with a clearly labelled Development Fallback):
- **Gemini**: Set `LLM_PROVIDER=gemini` (or `auto`) and `GEMINI_API_KEY=your_key`
- **OpenAI**: Set `LLM_PROVIDER=openai` (or `auto`) and `OPENAI_API_KEY=your_key`

### Step 2: Start Qdrant + Streamlit App
```bash
docker compose up --build
```
Open your browser at: **http://localhost:8501**  
Qdrant REST API / Dashboard is available at: **http://localhost:6333/dashboard**

### Persistence Verification
Restarting or stopping containers keeps all Qdrant vectors, uploaded documents, BM25 indexes, and downloaded models intact:
```bash
docker compose down
docker compose up
```
*(Only `docker compose down -v` deletes the persistent volumes.)*

---

## 5. Local Development Setup (Without Full App Container)

If you want to run Python locally on Windows/Linux while running Qdrant in Docker:

```bash
# 1. Start Qdrant only
docker compose up -d qdrant

# 2. Create Python 3.11 virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure .env (ensure QDRANT_HOST=localhost and QDRANT_URL=http://localhost:6333)
cp .env.example .env

# 5. Run Streamlit
streamlit run app.py
```

---

## 6. Running Tests & Evaluation

### Automated Unit & Integration Tests
The pytest suite uses deterministic test embeddings and Qdrant's `:memory:` mode so tests run fast and offline:
```bash
pytest -v
```
*(Or inside Docker: `docker compose run --rm app pytest -v`)*

### Retrieval Evaluation Benchmark
Compares **Semantic (Qdrant)**, **BM25**, **Hybrid (RRF)**, and **Hybrid (RRF) + Cross-Encoder** on `evaluation/sample_dataset.json`, reporting **Recall@K**, **MRR@K**, and **NDCG@K** from actual retrieved results:
```bash
# Against running Qdrant Docker container:
python -m evaluation.evaluate --k 3

# Or standalone using Qdrant :memory: mode:
python -m evaluation.evaluate --k 3 --in-memory
```

---

## 7. Security & Troubleshooting Notes
- **Never commit `.env`**: `.gitignore` excludes `.env`, `.env.*`, virtual environments, `data/uploads/*`, and `data/indexes/*`.
- **Qdrant Disconnected Error**: If Qdrant is stopped, the app intentionally displays a connection error instead of silently switching vector databases. Start Qdrant via `docker compose up -d qdrant`.
- **CPU vs GPU**: By default `EMBEDDING_DEVICE=auto` uses CUDA if PyTorch detects an NVIDIA GPU and falls back seamlessly to CPU on laptops.
- **First-Run Model Download Slow?**: Downloading MiniLM models happens once and is cached in `hf_model_cache` (Docker) or `~/.cache/huggingface` (local).
