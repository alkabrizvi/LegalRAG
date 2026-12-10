# NyayaRAG — Indian Legal Domain-Specific RAG System

A modular, source-grounded Retrieval-Augmented Generation (RAG) system built for Indian Constitutional and Statutory Law using **LangChain**, **ChromaDB**, **Sentence Transformers (`paraphrase-multilingual-mpnet-base-v2`, 768-dim)**, **BM25 + Reciprocal Rank Fusion (RRF)**, **Groq (`ChatGroq`)**, **FastAPI**, and a responsive **HTML5/CSS3/JS** research console.

## Indexed Dataset (`data/raw/`)

- **`Constitution.pdf`** — *The Constitution of India* (As on 1st May, 2024; 402 pages)
- **`bnss2023.pdf`** — *The Bharatiya Nagarik Suraksha Sanhita, 2023* (Act No. 46 of 2023; 249 pages)
- **`bsa2023.pdf`** — *The Bharatiya Sakshya Adhiniyam, 2023* (Act No. 47 of 2023; 47 pages)

## Architecture

1. **Inspection & Layout-Aware Extraction (`app/ingestion/`):**
   - `file_detector.py`: Detects formats, computes SHA-256 hashes, verifies extractable text vs scanned pages.
   - `document_loader.py` & `cleaner.py`: Strips Gazette/KrutiDev headers and running headers, pairs marginal side-notes with sections, extracts BNSS First Schedule offence tables row-by-row, and stores cleaned JSONL files in `data/processed/`.
   - `metadata_extractor.py`: Tracks `Document → Part / Schedule → Chapter → Section / Article` hierarchy without fabricating metadata.
2. **Hierarchical + Semantic Chunking (`app/ingestion/chunker.py`):**
   - Builds parent sections (`data/processed/parent_chunks.json`) and splits long sections using LangChain `SemanticChunker` + `RecursiveCharacterTextSplitter` with deterministic `chunk_id` and `parent_chunk_id`.
3. **Embeddings & Persistent Vector Store (`app/embeddings/`, `app/vectorstore/`):**
   - `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (verified 768-dim) via `HuggingFaceEmbeddings`.
   - Persistent `chroma_db/` with hash- and ID-based duplicate prevention.
4. **Hybrid Retrieval & Legal Regex (`app/retrieval/`, `app/nlp/`):**
   - Regex detection of Sections, Articles, Subsections, Clauses, Act aliases, Case Citations, Years, Dates, and Document Identifiers.
   - ChromaDB similarity + MMR search combined with `BM25Retriever`, `EnsembleRetriever`, custom RRF, exact-reference boosts, metadata filtering, and parent-context recovery.
5. **Groq LLM, LCEL & Memory (`app/generation/`, `app/memory/`):**
   - `ChatGroq` via LCEL (`RunnableLambda`, `RunnablePassthrough`, `ChatPromptTemplate`, `StrOutputParser`), strict source-grounded legal prompt, and `InMemoryChatMessageHistory` with standalone follow-up query rewriting.
6. **FastAPI + Web Frontend (`app/api/`, `frontend/`):**
   - REST endpoints (`/api/health`, `/api/documents`, `/api/retrieve`, `/api/chat`, `/api/sessions/{id}/history`, `/api/sessions/{id}/clear`, `/api/ingest`) and interactive citation-backed web UI.

## Quickstart

1. **Configure `.env`:**
   ```powershell
   Copy-Item .env.example .env
   # Edit .env and set GROQ_API_KEY=...
   ```
2. **Run Ingestion & Indexing (if rebuilding `chroma_db/`):**
   ```powershell
   .\.venv\Scripts\python.exe -m app.ingestion.pipeline
   ```
3. **Start the Application:**
   ```powershell
   .\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser.
4. **Run Tests:**
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```
