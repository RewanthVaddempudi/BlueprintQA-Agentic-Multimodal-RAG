"""Ingestion package for PDF rendering, visual FAISS indexing, and BM25 indexing."""

from ingestion.pdf_processor import process_pdf, PageRecord
from ingestion.visual_indexer import VisualIndexer
from ingestion.bm25_indexer import BM25Indexer
from ingestion.hybrid_retriever import IndexManager, get_index_manager

__all__ = [
    "process_pdf",
    "PageRecord",
    "VisualIndexer",
    "BM25Indexer",
    "IndexManager",
    "get_index_manager",
]
