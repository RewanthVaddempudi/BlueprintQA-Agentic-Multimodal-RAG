"""Retrieval tools exposed to the LangGraph agent."""

from typing import Optional
from langchain_core.tools import tool

from config import settings
from ingestion.hybrid_retriever import get_index_manager


@tool
def visual_search_tool(
    query: str,
    image_path: Optional[str] = None,
    doc_id: Optional[str] = None,
    top_k: int = settings.TOP_K_RETRIEVAL,
) -> list[dict]:
    """Search technical PDF page images using CLIP visual embeddings (text and/or part photo)."""
    manager = get_index_manager()
    hits = manager.visual_indexer.search(
        query_text=query,
        query_image_path=image_path,
        top_k=top_k,
        doc_id=doc_id,
    )
    if hits:
        return hits
    # Graceful fallback when CLIP is disabled (e.g. Render 512MB low-memory deployment)
    bm25_hits = manager.bm25_indexer.search(
        query_text=query, top_k=top_k, doc_id=doc_id
    )
    if bm25_hits:
        return bm25_hits
    pool = [
        p for p in manager.bm25_indexer.metadata
        if not doc_id or p.get("doc_id") == doc_id
    ]
    return [dict(p, score=0.1, retrieval_source="page_fallback") for p in pool[:top_k]]


@tool
def bm25_search_tool(
    query: str,
    doc_id: Optional[str] = None,
    top_k: int = settings.TOP_K_RETRIEVAL,
) -> list[dict]:
    """Search technical PDF pages using BM25 lexical matching for exact part numbers and spec codes."""
    manager = get_index_manager()
    return manager.bm25_indexer.search(
        query_text=query,
        top_k=top_k,
        doc_id=doc_id,
    )


@tool
def hybrid_rrf_tool(
    query: str,
    image_path: Optional[str] = None,
    doc_id: Optional[str] = None,
    top_k: int = settings.TOP_K_RETRIEVAL,
) -> list[dict]:
    """Combine CLIP visual search and BM25 lexical search using Reciprocal Rank Fusion and Cross-Encoder reranking."""
    manager = get_index_manager()
    return manager.hybrid_search(
        query_text=query,
        query_image_path=image_path,
        top_k=top_k,
        doc_id=doc_id,
    )
