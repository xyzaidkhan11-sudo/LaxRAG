"""Pydantic request and response schemas for the Legal RAG API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class RetrievalFilters(BaseModel):
    act_short: Optional[str] = None
    document_name: Optional[str] = None
    section_number: Optional[str] = None
    article_number: Optional[str] = None
    page_number: Optional[int] = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatMessage] = Field(default_factory=list)
    top_k: int = Field(default=6, ge=1, le=20)
    similarity_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    filters: Optional[RetrievalFilters] = None


class CitationSource(BaseModel):
    index: int
    parent_id: str
    child_id: str
    document_name: str
    act_name: str
    act_short: str
    unit_type: str
    unit_number: str
    unit_title: str
    part: str
    chapter: str
    page_number: int
    page_end: int
    rrf_score: float
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    excerpt: str
    full_text: str


class QueryResponse(BaseModel):
    answer: str
    rewritten_query: str
    citations: List[CitationSource]
    detected_signals: Dict[str, Any]
    latency_ms: float
    insufficient_context: bool = False


class IngestRequest(BaseModel):
    force_rebuild: bool = False


class DocumentSummary(BaseModel):
    document_name: str
    act_name: str
    act_short: str
    doc_type: str
    parent_chunks: int
    chapters_count: int
    max_page: int


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    embedding_dimension: int
    llm_model: str
    llm_configured: bool
    child_chunks_indexed: int
    parent_chunks_indexed: int
    bm25_chunks_indexed: int
    documents_count: int
