"""Persistent BM25 keyword index for exact legal section, article, and term matching."""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from app.config import settings
from app.ingestion.chunker import ChildChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[a-z0-9]+)*", re.IGNORECASE)


def tokenize_legal_text(text: str) -> List[str]:
    """Tokenize legal text preserving section/article numbers like '103', '21a', 'bns'."""
    return _TOKEN_RE.findall(text.lower())


class BM25LegalIndex:
    """BM25Okapi index over child chunks with metadata filtering support."""

    def __init__(self, index_path: Path = settings.bm25_index_path) -> None:
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._bm25: Optional[BM25Okapi] = None
        self._records: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists():
            try:
                with open(self.index_path, "rb") as f:
                    payload = pickle.load(f)
                self._bm25 = payload["bm25"]
                self._records = payload["records"]
            except Exception as exc:
                logger.warning("Failed to load BM25 index: %s", exc)
                self._bm25 = None
                self._records = []

    def save(self) -> None:
        with open(self.index_path, "wb") as f:
            pickle.dump({"bm25": self._bm25, "records": self._records}, f)

    def build(self, children: List[ChildChunk]) -> None:
        """Build and persist BM25 index from ChildChunk list."""
        self._records = [
            {
                "child_id": c.child_id,
                "parent_id": c.parent_id,
                "text": c.text,
                "metadata": c.metadata,
            }
            for c in children
        ]
        tokenized_corpus = [tokenize_legal_text(r["text"]) for r in self._records]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self.save()
        logger.info("Built BM25 index with %d child chunks", len(self._records))

    def count(self) -> int:
        return len(self._records)

    @staticmethod
    def _matches_filter(metadata: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
        if not filters:
            return True
        for key, val in filters.items():
            if val is None or val == "":
                continue
            meta_val = metadata.get(key)
            if meta_val is None:
                return False
            if isinstance(val, str):
                if val.lower() not in str(meta_val).lower():
                    return False
            elif meta_val != val:
                return False
        return True

    def search(
        self,
        query: str,
        k: int = 15,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Search BM25 index and return top-k (record, score) pairs."""
        if not self._bm25 or not self._records:
            return []

        tokens = tokenize_legal_text(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        scored_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )

        results: List[Tuple[Dict[str, Any], float]] = []
        for idx in scored_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            rec = self._records[idx]
            if not self._matches_filter(rec["metadata"], filters):
                continue
            results.append((rec, score))
            if len(results) >= k:
                break
        return results
