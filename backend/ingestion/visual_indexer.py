"""Visual vector store using CLIP embeddings and FAISS."""

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from config import settings

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None  # type: ignore

logger = logging.getLogger(__name__)


class VisualIndexer:
    """Manages CLIP embeddings and a persistent FAISS IndexFlatIP store (optional in low-memory deployments)."""

    def __init__(self, index_dir: Path | None = None) -> None:
        self.index_dir = index_dir or settings.INDEX_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_path = self.index_dir / "visual.faiss"
        self.meta_path = self.index_dir / "visual_meta.json"

        self._model: Optional[Any] = None
        self.index: Optional[Any] = None
        self.metadata: list[dict] = []
        self._disabled = (not settings.ENABLE_VISUAL_CLIP) or (faiss is None)

        self._load()

    @property
    def model(self) -> Any:
        """Lazy-load the local Hugging Face CLIP model (cache-first to avoid network hangs)."""
        if self._disabled:
            return None
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading CLIP model: %s", settings.CLIP_MODEL_NAME)
                try:
                    self._model = SentenceTransformer(
                        settings.CLIP_MODEL_NAME, local_files_only=True
                    )
                except Exception:
                    logger.info("CLIP model not in local cache, downloading once...")
                    self._model = SentenceTransformer(settings.CLIP_MODEL_NAME)
            except Exception as exc:
                logger.warning("CLIP visual model unavailable, disabling visual index: %s", exc)
                self._disabled = True
                return None
        return self._model

    def _load(self) -> None:
        """Load persisted FAISS index and metadata if present."""
        if self._disabled:
            if self.meta_path.exists():
                try:
                    self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
                except Exception:
                    self.metadata = []
            return
        if self.faiss_path.exists() and self.meta_path.exists():
            try:
                self.index = faiss.read_index(str(self.faiss_path))
                self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
                logger.info("Loaded visual FAISS index with %d pages.", len(self.metadata))
            except Exception as exc:
                logger.warning("Failed to load visual index, starting fresh: %s", exc)
                self.index = None
                self.metadata = []

    def _save(self) -> None:
        """Persist FAISS index and metadata to disk."""
        if self.index is not None:
            faiss.write_index(self.index, str(self.faiss_path))
        self.meta_path.write_text(
            json.dumps(self.metadata, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (vectors / norms).astype("float32")

    def add_pages(self, pages: list[dict]) -> int:
        """Encode page images with CLIP and add them to the FAISS index."""
        if not pages:
            return 0

        if self._disabled or self.model is None:
            self.metadata.extend(pages)
            self._save()
            return len(pages)

        images = []
        valid_pages = []
        for page in pages:
            img_path = Path(page["image_path"])
            if img_path.exists():
                with Image.open(img_path) as img:
                    images.append(img.convert("RGB"))
                valid_pages.append(page)

        if not valid_pages:
            return 0

        embeddings = self.model.encode(
            images, batch_size=8, convert_to_numpy=True, show_progress_bar=False
        )
        embeddings = self._l2_normalize(np.atleast_2d(embeddings))

        if self.index is None:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)

        self.index.add(embeddings)
        self.metadata.extend(valid_pages)
        self._save()
        return len(valid_pages)

    def search(
        self,
        query_text: Optional[str] = None,
        query_image_path: Optional[str] = None,
        top_k: int = 5,
        doc_id: Optional[str] = None,
    ) -> list[dict]:
        """Search visual index using text, an uploaded part photo, or both."""
        if self._disabled or self.index is None or self.index.ntotal == 0 or self.model is None:
            return []

        vectors: list[np.ndarray] = []

        if query_text and query_text.strip():
            txt_vec = self.model.encode(
                [query_text.strip()], convert_to_numpy=True, show_progress_bar=False
            )
            vectors.append(self._l2_normalize(np.atleast_2d(txt_vec)))

        if query_image_path and Path(query_image_path).exists():
            with Image.open(query_image_path) as img:
                img_vec = self.model.encode(
                    [img.convert("RGB")], convert_to_numpy=True, show_progress_bar=False
                )
            vectors.append(self._l2_normalize(np.atleast_2d(img_vec)))

        if not vectors:
            return []

        # Combine text and image vectors equally when both are provided
        if len(vectors) == 2:
            query_vec = self._l2_normalize(0.45 * vectors[0] + 0.55 * vectors[1])
        else:
            query_vec = vectors[0]

        search_k = min(max(top_k * 3, top_k), self.index.ntotal)
        scores, indices = self.index.search(query_vec, search_k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            if doc_id and item.get("doc_id") != doc_id:
                continue
            item["score"] = float(score)
            item["retrieval_source"] = "visual_clip"
            results.append(item)
            if len(results) >= top_k:
                break

        return results

    def remove_by_doc_name(self, doc_name: str) -> None:
        """Remove all pages belonging to doc_name and rebuild the FAISS index."""
        remaining = [p for p in self.metadata if p.get("doc_name") != doc_name]
        self.clear()
        if remaining:
            self.add_pages(remaining)

    def clear(self) -> None:
        """Reset the visual index and delete persisted files."""
        self.index = None
        self.metadata = []
        if self.faiss_path.exists():
            self.faiss_path.unlink()
        if self.meta_path.exists():
            self.meta_path.unlink()
        if self.faiss_path.exists():
            self.faiss_path.unlink()
        if self.meta_path.exists():
            self.meta_path.unlink()
