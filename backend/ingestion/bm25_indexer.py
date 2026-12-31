"""Lexical BM25 indexer optimized for part numbers, spec codes, and table lookups."""

import json
import logging
import re
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from config import settings

logger = logging.getLogger(__name__)

# Matches alphanumeric codes with hyphens/slashes/dots (e.g., LM358, R-104, 12V-DC, P/N)
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-/.][A-Za-z0-9]+)*")


def tokenize_technical_text(text: str) -> list[str]:
    """Tokenize technical manuals while preserving compound part codes and sub-tokens."""
    if not text:
        return []
    tokens: list[str] = []
    for match in TOKEN_PATTERN.findall(text):
        lower = match.lower()
        tokens.append(lower)
        # Also index sub-parts of hyphenated/slashed codes (e.g., "r-104" -> "r", "104")
        if any(sep in lower for sep in ("-", "/", ".")):
            for sub in re.split(r"[-/.]", lower):
                if sub:
                    tokens.append(sub)
    return tokens


class BM25Indexer:
    """Manages a persistent BM25Okapi index over extracted page text."""

    def __init__(self, index_dir: Path | None = None) -> None:
        self.index_dir = index_dir or settings.INDEX_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.index_dir / "bm25_meta.json"

        self.metadata: list[dict] = []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: Optional[BM25Okapi] = None

        self._load()

    def _rebuild_bm25(self) -> None:
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        else:
            self.bm25 = None

    def _load(self) -> None:
        if self.meta_path.exists():
            try:
                self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.tokenized_corpus = [
                    tokenize_technical_text(item.get("text", ""))
                    for item in self.metadata
                ]
                self._rebuild_bm25()
                logger.info("Loaded BM25 index with %d pages.", len(self.metadata))
            except Exception as exc:
                logger.warning("Failed to load BM25 index, starting fresh: %s", exc)
                self.metadata = []
                self.tokenized_corpus = []
                self.bm25 = None

    def _save(self) -> None:
        self.meta_path.write_text(
            json.dumps(self.metadata, indent=2), encoding="utf-8"
        )

    def add_pages(self, pages: list[dict]) -> int:
        """Add page text records to the BM25 index."""
        if not pages:
            return 0
        for page in pages:
            self.metadata.append(page)
            self.tokenized_corpus.append(tokenize_technical_text(page.get("text", "")))
        self._rebuild_bm25()
        self._save()
        return len(pages)

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        doc_id: Optional[str] = None,
    ) -> list[dict]:
        """Search the BM25 index for exact part numbers, codes, or keywords."""
        if self.bm25 is None or not query_text.strip():
            return []

        query_tokens = tokenize_technical_text(query_text)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )

        results: list[dict] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            item = dict(self.metadata[idx])
            if doc_id and item.get("doc_id") != doc_id:
                continue
            item["score"] = score
            item["retrieval_source"] = "bm25_lexical"
            results.append(item)
            if len(results) >= top_k:
                break

        return results

    def remove_by_doc_name(self, doc_name: str) -> None:
        """Remove all pages belonging to doc_name and rebuild BM25."""
        self.metadata = [p for p in self.metadata if p.get("doc_name") != doc_name]
        self.tokenized_corpus = [
            tokenize_technical_text(item.get("text", "")) for item in self.metadata
        ]
        self._rebuild_bm25()
        if self.metadata:
            self._save()
        elif self.meta_path.exists():
            self.meta_path.unlink()

    def clear(self) -> None:
        """Reset the BM25 index."""
        self.metadata = []
        self.tokenized_corpus = []
        self.bm25 = None
        if self.meta_path.exists():
            self.meta_path.unlink()
