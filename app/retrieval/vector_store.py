"""Persistent ChromaDB vector store and Parent-Child document store."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import settings
from app.ingestion.chunker import ChildChunk, ParentChunk
from app.retrieval.embeddings import get_embedding_model

logger = logging.getLogger(__name__)


class LegalVectorStore:
    """Manages persistent ChromaDB child embeddings and parent chunk lookup."""

    def __init__(
        self,
        persist_dir: Path = settings.chroma_persist_dir,
        collection_name: str = settings.chroma_collection_name,
        parent_store_path: Path = settings.parent_store_path,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.parent_store_path = Path(parent_store_path)

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.parent_store_path.parent.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._vectorstore = Chroma(
            client=self._client,
            collection_name=self.collection_name,
            embedding_function=get_embedding_model(),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._parents: Dict[str, Dict[str, Any]] = {}
        self._load_parents()

    def _load_parents(self) -> None:
        if self.parent_store_path.exists():
            try:
                with open(self.parent_store_path, "r", encoding="utf-8") as f:
                    self._parents = json.load(f)
            except Exception as exc:
                logger.warning("Failed to load parent store: %s", exc)
                self._parents = {}

    def _save_parents(self) -> None:
        with open(self.parent_store_path, "w", encoding="utf-8") as f:
            json.dump(self._parents, f, ensure_ascii=False, indent=2)

    def count(self) -> int:
        """Return total number of child chunks stored in ChromaDB."""
        return self._client.get_or_create_collection(self.collection_name).count()

    def parent_count(self) -> int:
        return len(self._parents)

    def clear(self) -> None:
        """Reset both ChromaDB collection and parent store."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._vectorstore = Chroma(
            client=self._client,
            collection_name=self.collection_name,
            embedding_function=get_embedding_model(),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._parents = {}
        self._save_parents()

    def add_chunks(
        self,
        parents: List[ParentChunk],
        children: List[ChildChunk],
        batch_size: int = 128,
    ) -> None:
        """Persist parent chunks to JSON and child chunks + embeddings to ChromaDB."""
        for p in parents:
            self._parents[p.parent_id] = {
                "parent_id": p.parent_id,
                "text": p.text,
                "metadata": p.metadata,
            }
        self._save_parents()

        total = len(children)
        for start in range(0, total, batch_size):
            batch = children[start : start + batch_size]
            docs = [
                Document(page_content=c.text, metadata=c.metadata)
                for c in batch
            ]
            ids = [c.child_id for c in batch]
            self._vectorstore.add_documents(documents=docs, ids=ids)
            logger.info("Indexed child chunks %d-%d / %d", start + 1, min(start + batch_size, total), total)

    def get_parent(self, parent_id: str) -> Optional[Dict[str, Any]]:
        return self._parents.get(parent_id)

    def get_all_parents(self) -> Dict[str, Dict[str, Any]]:
        return self._parents

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 10,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """Run semantic similarity search returning (Document, cosine_similarity) pairs."""
        if self.count() == 0:
            return []

        kwargs: Dict[str, Any] = {"k": k}
        if where:
            kwargs["filter"] = where

        # LangChain Chroma returns relevance_score in [0, 1] for cosine space
        results = self._vectorstore.similarity_search_with_relevance_scores(query, **kwargs)
        return results

    def list_documents_summary(self) -> List[Dict[str, Any]]:
        """Aggregate document-level metadata from stored parent chunks."""
        summary: Dict[str, Dict[str, Any]] = {}
        for p in self._parents.values():
            meta = p.get("metadata", {})
            doc_name = str(meta.get("document_name", "Unknown"))
            if doc_name not in summary:
                summary[doc_name] = {
                    "document_name": doc_name,
                    "act_name": meta.get("act_name", doc_name),
                    "act_short": meta.get("act_short", doc_name),
                    "doc_type": meta.get("doc_type", "statute"),
                    "parent_chunks": 0,
                    "chapters": set(),
                    "max_page": 0,
                }
            entry = summary[doc_name]
            entry["parent_chunks"] += 1
            if meta.get("chapter"):
                entry["chapters"].add(str(meta["chapter"]))
            page_end = int(meta.get("page_end") or meta.get("page_number") or 0)
            if page_end > entry["max_page"]:
                entry["max_page"] = page_end

        output = []
        for entry in summary.values():
            output.append(
                {
                    "document_name": entry["document_name"],
                    "act_name": entry["act_name"],
                    "act_short": entry["act_short"],
                    "doc_type": entry["doc_type"],
                    "parent_chunks": entry["parent_chunks"],
                    "chapters_count": len(entry["chapters"]),
                    "max_page": entry["max_page"],
                }
            )
        return sorted(output, key=lambda x: x["document_name"])
