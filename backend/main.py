"""FastAPI entrypoint for BlueprintQA."""

import logging
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.graph import run_agent
from config import settings
from evaluation.eval_pipeline import evaluate_pipeline
from ingestion.hybrid_retriever import get_index_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("blueprintqa")

app = FastAPI(
    title="BlueprintQA: Agentic Multimodal RAG for Technical Schematics",
    description="Vision-First Agentic Multimodal RAG for technical manuals & schematics",
    version="1.0.0",
)

allow_all_origins = "*" in settings.CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all_origins else settings.CORS_ORIGINS,
    allow_credentials=not allow_all_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve rendered PDF page images for interactive visual citations
app.mount(
    "/static/pages",
    StaticFiles(directory=str(settings.PAGES_DIR)),
    name="static-pages",
)


class EvalRequest(BaseModel):
    run_full_agent: bool = False


@app.get("/health")
def health_check() -> dict:
    """Return service health, active VLM provider, and index statistics."""
    manager = get_index_manager()
    return {
        "status": "ok",
        "vlm_provider": settings.VLM_PROVIDER,
        "clip_model": settings.CLIP_MODEL_NAME if settings.ENABLE_VISUAL_CLIP else "disabled (low-memory)",
        "documents_count": len(manager.documents),
        "indexed_pages": len(manager.bm25_indexer.metadata) or len(manager.visual_indexer.metadata),
    }


@app.get("/documents")
def list_documents() -> dict:
    """List unique indexed technical PDF manuals (deduplicated by filename)."""
    manager = get_index_manager()
    seen: set[str] = set()
    unique_docs: list[dict] = []
    for doc in manager.documents:
        name = doc.get("doc_name", "")
        if name in seen:
            continue
        seen.add(name)
        unique_docs.append(doc)
    return {"documents": unique_docs}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    """Delete a specific manual and rebuild visual/BM25 indexes."""
    manager = get_index_manager()
    deleted = manager.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "deleted", "doc_id": doc_id}


@app.delete("/documents")
def clear_documents() -> dict:
    """Clear all indexed manuals from disk and memory."""
    manager = get_index_manager()
    manager.clear_all()
    return {"status": "cleared"}


@app.post("/upload")
async def upload_manual(file: UploadFile = File(...)) -> dict:
    """Upload a technical PDF manual, render pages as PNGs, and index into FAISS + BM25."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_name = Path(file.filename).name
    manager = get_index_manager()

    # Prevent duplicate indexing of the same filename
    for existing in manager.documents:
        if existing.get("doc_name") == safe_name:
            return {"status": "already_indexed", "document": existing}

    dest_path = settings.UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{safe_name}"

    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        doc_meta = manager.ingest_pdf(pdf_path=dest_path, filename=safe_name)
        return {"status": "indexed", "document": doc_meta}
    except Exception as exc:
        logger.exception("PDF ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}")


@app.post("/query")
async def query_manuals(
    query: str = Form(...),
    doc_id: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
) -> dict:
    """Run the LangGraph CRAG agent with a text query and optional part photo."""
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query text cannot be empty.")

    image_path: Optional[str] = None
    if image and image.filename:
        ext = Path(image.filename).suffix or ".png"
        saved_img = settings.UPLOADS_DIR / f"part_{uuid.uuid4().hex[:10]}{ext}"
        with saved_img.open("wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        image_path = str(saved_img.resolve())

    result = run_agent(
        query=query.strip(),
        image_path=image_path,
        doc_id=doc_id or None,
    )

    return {
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
        "trace": result.get("trace", []),
        "route": result.get("route"),
        "relevance_confidence": result.get("relevance_confidence"),
        "clarifying_question": result.get("clarifying_question"),
        "retry_count": result.get("retry_count", 0),
    }


@app.post("/eval")
def run_evaluation(payload: EvalRequest | None = None) -> dict:
    """Compute Recall@5, MRR, and Groundedness on golden_set.json."""
    run_full = payload.run_full_agent if payload else False
    return evaluate_pipeline(run_full_agent=run_full)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.BACKEND_HOST,
        port=settings.BACKEND_PORT,
        reload=True,
    )
