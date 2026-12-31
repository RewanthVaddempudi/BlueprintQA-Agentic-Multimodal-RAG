# BlueprintQA: Agentic Multimodal RAG for Technical Schematics

**Live App (Vercel):** https://blueprint-qa-agentic-multimodal-rag.vercel.app/  
**Live API Docs (Render):** https://blueprintqa-agentic-multimodal-rag.onrender.com/docs

**BlueprintQA** is a Vision-First Agentic Multimodal RAG system for technical engineering manuals, wiring diagrams, and schematics. Instead of relying on brittle OCR that breaks diagrams and tables, BlueprintQA renders PDF pages as high-resolution images, indexes them with local Hugging Face CLIP embeddings (`FAISS`) + technical-code `BM25`, and orchestrates retrieval and self-correction via a **LangGraph CRAG** (`StateGraph`) agent.

## Architecture

- **Ingestion (`backend/ingestion/`)**:
  - `pdf_processor.py`: Renders PDF pages to PNGs via `PyMuPDF` (`fitz`) and extracts embedded text metadata.
  - `visual_indexer.py`: Local Hugging Face CLIP (`clip-ViT-B-32`) + `FAISS` (`IndexFlatIP`) for visual diagram and part-photo similarity search.
  - `bm25_indexer.py`: `rank_bm25` with technical-code tokenization (preserving part numbers like `LM358`, `R-104`, `24V-DC`).
  - `hybrid_retriever.py`: Reciprocal Rank Fusion (`RRF`) + Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`).
- **LangGraph Agent (`backend/agent/`)**:
  - `router` → `retrieve` → `grade_relevance` (CRAG) → `rewrite_query` (up to 2 retries) or `generate_answer` / `fallback_clarify`.
  - Supports **Google Gemini** (`gemini-2.5-flash`) or **Groq** (`qwen/qwen3.8-27b`) via `.env`.
- **Evaluation (`backend/evaluation/`)**:
  - `eval_pipeline.py`: Computes **Recall@5**, **MRR**, and **Groundedness** on `golden_set.json`.
- **Frontend (`frontend/`)**:
  - React + Vite + Tailwind dark-mode dashboard with PDF uploader, multimodal chat (text + part photo), interactive bounding-box Visual Citation Viewer, and collapsible LangGraph Agent Trace Panel.

## Quickstart (Windows PowerShell)

### 1. Configure Environment Variables

```powershell
cd c:\Users\rewan\OneDrive\Desktop\Python\BlueprintQA
Copy-Item .env.example .env
# Edit .env and set GOOGLE_API_KEY (or GROQ_API_KEY and VLM_PROVIDER=groq)
```

### 2. Run the FastAPI Backend

```powershell
cd c:\Users\rewan\OneDrive\Desktop\Python\BlueprintQA\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

Backend API docs will be available at `http://localhost:8001/docs`.

### 3. Run the React + Vite Frontend

Open a second PowerShell terminal:

```powershell
cd c:\Users\rewan\OneDrive\Desktop\Python\BlueprintQA\frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

### 4. Run Evaluation

```powershell
cd c:\Users\rewan\OneDrive\Desktop\Python\BlueprintQA\backend
.\.venv\Scripts\Activate.ps1
python -m evaluation.eval_pipeline
```

Or click **Run Eval** in the BlueprintQA UI header.

## Docker Compose (Optional)

```powershell
cd c:\Users\rewan\OneDrive\Desktop\Python\BlueprintQA
Copy-Item .env.example .env
docker compose up --build
```
