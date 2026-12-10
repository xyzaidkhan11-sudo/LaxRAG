"""Hierarchical (Parent-Child) + Semantic Chunking for legal documents."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.ingestion.cleaner import content_hash
from app.ingestion.hierarchy_parser import LegalUnit


@dataclass
class ParentChunk:
    """Coarse-grained legal context chunk (typically a full Section/Article or sub-group)."""

    parent_id: str
    text: str
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class ChildChunk:
    """Fine-grained retrieval chunk linked to a ParentChunk via parent_id."""

    child_id: str
    parent_id: str
    text: str
    metadata: Dict[str, object] = field(default_factory=dict)


_LEGAL_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.?!;:])\s+(?=[A-Z0-9(\[\"'])|(?=\n\s*(?:\(\d+\)|\([a-z]{1,3}\)|Explanation|Illustration|Provided that))"
)


def _split_into_legal_sentences(text: str) -> List[str]:
    """Split legal text into atomic sentences/clauses without breaking section markers."""
    parts = _LEGAL_SENTENCE_SPLIT_RE.split(text.strip())
    sentences = [p.strip() for p in parts if p and p.strip()]
    return sentences if sentences else [text.strip()]


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return float(np.dot(a, b) / denom)


def _semantic_group_sentences(
    sentences: List[str],
    embed_fn: Optional[Callable[[List[str]], np.ndarray]],
    max_chunk_size: int,
    overlap_chars: int,
    similarity_threshold: float,
) -> List[str]:
    """Group sentences into semantically coherent child chunks.

    Uses embedding cosine similarity between adjacent sentences when `embed_fn` is
    provided, and falls back to legal-boundary RecursiveCharacterTextSplitter for
    oversized single sentences.
    """
    if not sentences:
        return []

    if len(sentences) == 1:
        if len(sentences[0]) <= max_chunk_size:
            return sentences
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=overlap_chars,
            separators=["\n\n", "\n", "; ", ". ", " "],
        )
        return splitter.split_text(sentences[0])

    embeddings: Optional[np.ndarray] = None
    if embed_fn is not None and len(sentences) >= 2:
        try:
            embeddings = np.asarray(embed_fn(sentences), dtype=np.float32)
        except Exception:
            embeddings = None

    chunks: List[str] = []
    current_group: List[str] = [sentences[0]]
    current_len = len(sentences[0])

    for i in range(1, len(sentences)):
        sent = sentences[i]
        sim = 1.0
        if embeddings is not None:
            sim = _cosine_sim(embeddings[i - 1], embeddings[i])

        would_exceed = (current_len + 1 + len(sent)) > max_chunk_size
        semantic_break = (
            embeddings is not None
            and sim < similarity_threshold
            and current_len >= int(max_chunk_size * 0.45)
        )

        if would_exceed or semantic_break:
            chunks.append(" ".join(current_group).strip())
            # Carry over last sentence as semantic overlap if it fits comfortably
            if overlap_chars > 0 and len(current_group[-1]) <= overlap_chars * 2:
                current_group = [current_group[-1], sent]
                current_len = len(current_group[0]) + 1 + len(sent)
            else:
                current_group = [sent]
                current_len = len(sent)
        else:
            current_group.append(sent)
            current_len += 1 + len(sent)

    if current_group:
        chunks.append(" ".join(current_group).strip())

    # Ensure no chunk exceeds max_chunk_size significantly
    final_chunks: List[str] = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=overlap_chars,
        separators=["\n\n", "\n", "; ", ". ", " "],
    )
    for c in chunks:
        if len(c) > int(max_chunk_size * 1.25):
            final_chunks.extend(splitter.split_text(c))
        else:
            final_chunks.append(c)
    return final_chunks


def _build_context_prefix(unit: LegalUnit) -> str:
    """Create a concise hierarchical header for embedding & BM25 context."""
    parts = [unit.act_short]
    if unit.part:
        parts.append(unit.part)
    if unit.chapter:
        parts.append(unit.chapter)
    if unit.unit_type in {"Section", "Article"} and unit.unit_number:
        label = f"{unit.unit_type} {unit.unit_number}"
        if unit.unit_title:
            label += f": {unit.unit_title}"
        parts.append(label)
    elif unit.unit_title:
        parts.append(unit.unit_title)
    return f"[{' | '.join(parts)}]"


def create_hierarchical_chunks(
    units: Sequence[LegalUnit],
    embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    child_chunk_size: int = settings.child_chunk_size,
    child_overlap: int = settings.child_chunk_overlap,
    parent_max_size: int = settings.parent_chunk_max_size,
    semantic_threshold: float = settings.semantic_similarity_threshold,
) -> tuple[List[ParentChunk], List[ChildChunk]]:
    """Build Parent and Child chunks from parsed LegalUnits with deduplication."""
    parents: List[ParentChunk] = []
    children: List[ChildChunk] = []
    seen_hashes: set[str] = set()

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_max_size,
        chunk_overlap=200,
        separators=["\n\n", "\n(", "\n", ". ", " "],
    )

    for unit in units:
        prefix = _build_context_prefix(unit)
        parent_texts = (
            [unit.text]
            if len(unit.text) <= parent_max_size
            else parent_splitter.split_text(unit.text)
        )

        for p_idx, p_text in enumerate(parent_texts):
            h = content_hash(p_text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            parent_id = f"{unit.unit_id}_p{p_idx}"
            base_meta: Dict[str, object] = {
                "parent_id": parent_id,
                "document_name": unit.document_name,
                "act_name": unit.act_name,
                "act_short": unit.act_short,
                "doc_type": unit.doc_type,
                "unit_type": unit.unit_type,
                "section_number": unit.unit_number if unit.unit_type == "Section" else "",
                "article_number": unit.unit_number if unit.unit_type == "Article" else "",
                "unit_number": unit.unit_number,
                "unit_title": unit.unit_title,
                "part": unit.part,
                "chapter": unit.chapter,
                "page_number": unit.page_start,
                "page_end": unit.page_end,
                "clauses": ", ".join(unit.clauses[:10]),
                "legal_references": ", ".join(unit.legal_references[:10]),
            }

            full_parent_text = f"{prefix}\n{p_text}"
            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    text=full_parent_text,
                    metadata=dict(base_meta),
                )
            )

            sentences = _split_into_legal_sentences(p_text)
            child_texts = _semantic_group_sentences(
                sentences=sentences,
                embed_fn=embed_fn,
                max_chunk_size=child_chunk_size,
                overlap_chars=child_overlap,
                similarity_threshold=semantic_threshold,
            )

            for c_idx, c_text in enumerate(child_texts):
                if len(c_text.strip()) < 20:
                    continue
                child_id = hashlib.sha1(f"{parent_id}_c{c_idx}_{c_text[:40]}".encode("utf-8")).hexdigest()[:16]
                child_meta = dict(base_meta)
                child_meta["child_id"] = child_id
                child_meta["chunk_index"] = c_idx
                children.append(
                    ChildChunk(
                        child_id=child_id,
                        parent_id=parent_id,
                        text=f"{prefix}\n{c_text}",
                        metadata=child_meta,
                    )
                )

    return parents, children
