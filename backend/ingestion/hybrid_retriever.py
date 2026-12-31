"""Hybrid retrieval combining Visual FAISS + BM25 via RRF and Cross-Encoder reranking."""

import json
import logging
from pathlib import Path
import shutil
import threading
from typing import Optional
import uuid

from config import settings
from ingestion.pdf_processor import process_pdf
from ingestion.visual_indexer import VisualIndexer
from ingestion.bm25_indexer import BM25Indexer

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60,
    top_n: int = 10,
) -> list[dict]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF)."""
    fused_scores: dict[str, float] = {}
    page_store: dict[str, dict] = {}
    sources_map: dict[str, set[str]] = {}

    for result_list in ranked_lists:
        for rank, item in enumerate(result_list, start=1):
            key = f"{item['doc_id']}::{item['page_number']}"
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in page_store:
                page_store[key] = dict(item)
            sources_map.setdefault(key, set()).add(
                item.get("retrieval_source", "unknown")
            )

    sorted_keys = sorted(
        fused_scores.keys(), key=lambda key: fused_scores[key], reverse=True
    )

    fused_results: list[dict] = []
    for key in sorted_keys[:top_n]:
        record = page_store[key]
        record["rrf_score"] = fused_scores[key]
        record["score"] = fused_scores[key]
        record["retrieval_source"] = "+".join(sorted(sources_map[key]))
        fused_results.append(record)

    return fused_results


class IndexManager:
    """Coordinates PDF ingestion, document registry, visual/BM25 search, and reranking."""

    def __init__(self) -> None:
        self.visual_indexer = VisualIndexer()
        self.bm25_indexer = BM25Indexer()
        self.docs_path = settings.INDEX_DIR / "documents.json"
        self.documents: list[dict] = self._load_documents()
        self._cross_encoder = None
        self._cross_encoder_failed = False

    def _load_documents(self) -> list[dict]:
        if self.docs_path.exists():
            try:
                return json.loads(self.docs_path.read_text(encoding="utf-8"))
            except Exception:
                return []
        return []

    def _save_documents(self) -> None:
        self.docs_path.write_text(
            json.dumps(self.documents, indent=2), encoding="utf-8"
        )

    def _get_cross_encoder(self):
        """Lazy-load Cross-Encoder reranker if enabled."""
        if not settings.ENABLE_CROSS_ENCODER or self._cross_encoder_failed:
            return None
        if self._cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder

                logger.info(
                    "Loading Cross-Encoder model: %s", settings.CROSS_ENCODER_MODEL_NAME
                )
                try:
                    self._cross_encoder = CrossEncoder(
                        settings.CROSS_ENCODER_MODEL_NAME, local_files_only=True
                    )
                except Exception:
                    logger.info("Cross-Encoder not in local cache, downloading once...")
                    self._cross_encoder = CrossEncoder(settings.CROSS_ENCODER_MODEL_NAME)
            except Exception as exc:
                logger.warning("Cross-Encoder unavailable, skipping rerank: %s", exc)
                self._cross_encoder_failed = True
                return None
        return self._cross_encoder

    def ingest_pdf(self, pdf_path: Path, filename: str) -> dict:
        """Process a PDF manual into page PNGs and index into FAISS + BM25."""
        doc_id = uuid.uuid4().hex[:12]
        page_records = process_pdf(pdf_path=pdf_path, doc_id=doc_id, doc_name=filename)
        page_dicts = [p.to_dict() for p in page_records]

        self.visual_indexer.add_pages(page_dicts)
        self.bm25_indexer.add_pages(page_dicts)

        doc_meta = {
            "doc_id": doc_id,
            "doc_name": filename,
            "page_count": len(page_dicts),
            "preview_url": page_dicts[0]["image_url"] if page_dicts else None,
        }
        self.documents.append(doc_meta)
        self._save_documents()
        return doc_meta

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document (and any duplicate copies with the same filename) from all indexes."""
        target = next((d for d in self.documents if d.get("doc_id") == doc_id), None)
        if target is None:
            return False

        target_name = target.get("doc_name", "")
        removed_ids = [
            d.get("doc_id") for d in self.documents if d.get("doc_name") == target_name
        ]
        self.documents = [
            d for d in self.documents if d.get("doc_name") != target_name
        ]
        self._save_documents()

        self.visual_indexer.remove_by_doc_name(target_name)
        self.bm25_indexer.remove_by_doc_name(target_name)

        for rid in removed_ids:
            if rid:
                page_dir = settings.PAGES_DIR / rid
                if page_dir.exists():
                    shutil.rmtree(page_dir, ignore_errors=True)
        return True

    def clear_all(self) -> None:
        """Remove all indexed manuals, FAISS/BM25 indexes, and rendered page images."""
        self.documents = []
        self._save_documents()
        self.visual_indexer.clear()
        self.bm25_indexer.clear()
        if settings.PAGES_DIR.exists():
            for child in settings.PAGES_DIR.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)

    def rerank(self, query_text: str, candidates: list[dict], top_k: int) -> list[dict]:
        """Rerank candidates using Cross-Encoder blended with RRF score."""
        if not candidates or not query_text.strip():
            return candidates[:top_k]

        cross_encoder = self._get_cross_encoder()
        if cross_encoder is None:
            return candidates[:top_k]

        pairs = []
        valid_indices = []
        for idx, item in enumerate(candidates):
            snippet = (item.get("text") or "").strip()[:1200]
            if snippet:
                pairs.append((query_text, snippet))
                valid_indices.append(idx)

        if not pairs:
            return candidates[:top_k]

        try:
            ce_scores = cross_encoder.predict(pairs)
            # Normalize CE scores with sigmoid to [0, 1] and blend with RRF
            for idx, raw_ce in zip(valid_indices, ce_scores):
                ce_prob = float(1.0 / (1.0 + pow(2.718281828, -float(raw_ce))))
                base_rrf = float(candidates[idx].get("rrf_score", candidates[idx].get("score", 0.0)))
                candidates[idx]["cross_encoder_score"] = ce_prob
                candidates[idx]["score"] = 0.65 * ce_prob + 0.35 * min(base_rrf * 30.0, 1.0)
            candidates.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        except Exception as exc:
            logger.warning("Cross-Encoder reranking failed: %s", exc)

        return candidates[:top_k]

    def hybrid_search(
        self,
        query_text: Optional[str] = None,
        query_image_path: Optional[str] = None,
        top_k: int = 5,
        doc_id: Optional[str] = None,
    ) -> list[dict]:
        """Execute Visual + BM25 search, fuse with RRF, and rerank."""
        candidate_k = max(top_k * 2, 8)
        visual_hits = self.visual_indexer.search(
            query_text=query_text,
            query_image_path=query_image_path,
            top_k=candidate_k,
            doc_id=doc_id,
        )
        bm25_hits = (
            self.bm25_indexer.search(
                query_text=query_text, top_k=candidate_k, doc_id=doc_id
            )
            if query_text
            else []
        )

        ranked_lists = [lst for lst in (visual_hits, bm25_hits) if lst]
        if not ranked_lists:
            return []

        fused = reciprocal_rank_fusion(ranked_lists, k=60, top_n=candidate_k)
        return self.rerank(query_text or "", fused, top_k=top_k)


_index_manager: Optional[IndexManager] = None
_index_manager_lock = threading.Lock()


def get_index_manager() -> IndexManager:
    """Thread-safe singleton accessor for the shared IndexManager."""
    global _index_manager
    if _index_manager is None:
        with _index_manager_lock:
            if _index_manager is None:
                _index_manager = IndexManager()
    return _index_manager
