"""Hybrid Retrieval Pipeline: BM25 + Vector Search + RRF + Metadata Filtering + Parent-Child Expansion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.config import settings
from app.retrieval.bm25_index import BM25LegalIndex
from app.retrieval.legal_regex import LegalQuerySignals, extract_legal_query_signals
from app.retrieval.vector_store import LegalVectorStore


@dataclass
class RetrievedContext:
    """A retrieved legal passage expanded to its parent context with full provenance."""

    parent_id: str
    child_id: str
    text: str
    child_excerpt: str
    rrf_score: float
    vector_score: Optional[float]
    bm25_score: Optional[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


def _build_chroma_where(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Build a ChromaDB `where` filter dict from non-empty exact-match filters."""
    if not filters:
        return None
    clauses: List[Dict[str, Any]] = []
    exact_keys = ("document_name", "act_short", "act_name", "section_number", "article_number", "page_number")
    for key in exact_keys:
        val = filters.get(key)
        if val is not None and val != "":
            clauses.append({key: val})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class HybridLegalRetriever:
    """Combines dense semantic search, BM25 keyword search, RRF, and parent-child expansion."""

    def __init__(
        self,
        vector_store: Optional[LegalVectorStore] = None,
        bm25_index: Optional[BM25LegalIndex] = None,
    ) -> None:
        self.vector_store = vector_store or LegalVectorStore()
        self.bm25_index = bm25_index or BM25LegalIndex()

    def retrieve(
        self,
        query: str,
        top_k: int = settings.default_top_k,
        similarity_threshold: float = settings.similarity_threshold,
        explicit_filters: Optional[Dict[str, Any]] = None,
        use_auto_regex_filters: bool = True,
        mode: str = "hybrid",  # "hybrid" | "vector" | "bm25"
    ) -> tuple[List[RetrievedContext], LegalQuerySignals]:
        """Execute retrieval and return parent-expanded contexts + detected legal signals."""
        clean_query = (query or "").strip()
        if not clean_query:
            return [], LegalQuerySignals()

        signals = extract_legal_query_signals(clean_query)
        merged_filters: Dict[str, Any] = {}
        if use_auto_regex_filters:
            merged_filters.update(signals.to_metadata_filters())
        if explicit_filters:
            for k, v in explicit_filters.items():
                if v is not None and v != "":
                    merged_filters[k] = v

        chroma_where = _build_chroma_where(merged_filters)
        candidate_k = max(top_k * 4, 20)

        vector_hits: List[tuple[str, str, Dict[str, Any], float]] = []
        bm25_hits: List[tuple[str, str, Dict[str, Any], float]] = []

        if mode in ("hybrid", "vector"):
            raw_vec = self.vector_store.similarity_search_with_scores(
                clean_query, k=candidate_k, where=chroma_where
            )
            # If strict auto-filter returned nothing, fall back to act-only or unfiltered search
            if not raw_vec and chroma_where and not explicit_filters:
                fallback_where = _build_chroma_where(
                    {"act_short": merged_filters["act_short"]} if "act_short" in merged_filters else None
                )
                raw_vec = self.vector_store.similarity_search_with_scores(
                    clean_query, k=candidate_k, where=fallback_where
                )

            for doc, score in raw_vec:
                if score >= similarity_threshold or mode == "hybrid":
                    cid = str(doc.metadata.get("child_id", ""))
                    vector_hits.append((cid, doc.page_content, dict(doc.metadata), float(score)))

        if mode in ("hybrid", "bm25"):
            raw_bm25 = self.bm25_index.search(clean_query, k=candidate_k, filters=merged_filters)
            if not raw_bm25 and merged_filters and not explicit_filters:
                fallback_bm25 = {"act_short": merged_filters["act_short"]} if "act_short" in merged_filters else None
                raw_bm25 = self.bm25_index.search(clean_query, k=candidate_k, filters=fallback_bm25)

            for rec, score in raw_bm25:
                bm25_hits.append((rec["child_id"], rec["text"], dict(rec["metadata"]), float(score)))

        # Reciprocal Rank Fusion (RRF)
        rrf_k = settings.rrf_k
        fused: Dict[str, Dict[str, Any]] = {}

        for rank, (cid, text, meta, v_score) in enumerate(vector_hits, start=1):
            key = cid or f"{meta.get('parent_id', '')}_{rank}"
            entry = fused.setdefault(
                key,
                {
                    "child_id": cid,
                    "text": text,
                    "metadata": meta,
                    "rrf": 0.0,
                    "vector_score": None,
                    "bm25_score": None,
                },
            )
            entry["rrf"] += settings.vector_weight * (1.0 / (rrf_k + rank))
            entry["vector_score"] = v_score

        for rank, (cid, text, meta, b_score) in enumerate(bm25_hits, start=1):
            key = cid or f"{meta.get('parent_id', '')}_{rank}"
            entry = fused.setdefault(
                key,
                {
                    "child_id": cid,
                    "text": text,
                    "metadata": meta,
                    "rrf": 0.0,
                    "vector_score": None,
                    "bm25_score": None,
                },
            )
            entry["rrf"] += settings.bm25_weight * (1.0 / (rrf_k + rank))
            entry["bm25_score"] = b_score

        # Exact legal citation boost when section/article number matches query
        for entry in fused.values():
            meta = entry["metadata"]
            if signals.section_numbers and str(meta.get("section_number", "")).upper() in signals.section_numbers:
                entry["rrf"] += 0.025
            if signals.article_numbers and str(meta.get("article_number", "")).upper() in signals.article_numbers:
                entry["rrf"] += 0.025

        ranked_children = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)

        # Parent-child deduplication & expansion
        contexts: List[RetrievedContext] = []
        seen_parents: set[str] = set()

        for item in ranked_children:
            # Filter out weak vector-only noise in hybrid mode if no BM25 match
            if (
                item["bm25_score"] is None
                and item["vector_score"] is not None
                and item["vector_score"] < similarity_threshold
            ):
                continue

            meta = item["metadata"]
            parent_id = str(meta.get("parent_id", ""))
            if parent_id and parent_id in seen_parents:
                continue
            if parent_id:
                seen_parents.add(parent_id)

            parent_record = self.vector_store.get_parent(parent_id) if parent_id else None
            full_text = parent_record["text"] if parent_record else item["text"]
            full_meta = dict(parent_record["metadata"]) if parent_record else meta

            contexts.append(
                RetrievedContext(
                    parent_id=parent_id,
                    child_id=item["child_id"],
                    text=full_text,
                    child_excerpt=item["text"],
                    rrf_score=round(item["rrf"], 6),
                    vector_score=round(item["vector_score"], 4) if item["vector_score"] is not None else None,
                    bm25_score=round(item["bm25_score"], 4) if item["bm25_score"] is not None else None,
                    metadata=full_meta,
                )
            )
            if len(contexts) >= top_k:
                break

        return contexts, signals
