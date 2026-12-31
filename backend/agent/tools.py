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
    return manager.visual_indexer.search(
        query_text=query,
        query_image_path=image_path,
        top_k=top_k,
        doc_id=doc_id,
    )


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
