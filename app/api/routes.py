"""FastAPI API routes for health, document metadata, ingestion, and legal RAG chat."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Iterator, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.api.schemas import (
    CitationSource,
    DocumentSummary,
    HealthResponse,
    IngestRequest,
    QueryRequest,
    QueryResponse,
)
from app.config import settings
from app.ingestion.pipeline import run_ingestion
from app.llm.groq_client import GroqLegalLLM
from app.retrieval.bm25_index import BM25LegalIndex
from app.retrieval.hybrid_retriever import HybridLegalRetriever, RetrievedContext
from app.retrieval.vector_store import LegalVectorStore

router = APIRouter(prefix="/api", tags=["Legal RAG"])

# Lazy-initialized singletons so startup is fast and models are loaded once
_vector_store: LegalVectorStore | None = None
_bm25_index: BM25LegalIndex | None = None
_retriever: HybridLegalRetriever | None = None
_llm_client: GroqLegalLLM | None = None


def get_vector_store() -> LegalVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = LegalVectorStore()
    return _vector_store


def get_bm25_index() -> BM25LegalIndex:
    global _bm25_index
    if _bm25_index is None:
        _bm25_index = BM25LegalIndex()
    return _bm25_index


def get_retriever() -> HybridLegalRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridLegalRetriever(
            vector_store=get_vector_store(),
            bm25_index=get_bm25_index(),
        )
    return _retriever


def get_llm_client() -> GroqLegalLLM:
    global _llm_client
    if _llm_client is None:
        _llm_client = GroqLegalLLM()
    return _llm_client


def _contexts_to_citations(contexts: List[RetrievedContext]) -> List[CitationSource]:
    citations: List[CitationSource] = []
    for idx, ctx in enumerate(contexts, start=1):
        meta = ctx.metadata
        citations.append(
            CitationSource(
                index=idx,
                parent_id=ctx.parent_id,
                child_id=ctx.child_id,
                document_name=str(meta.get("document_name", "")),
                act_name=str(meta.get("act_name", "")),
                act_short=str(meta.get("act_short", "")),
                unit_type=str(meta.get("unit_type", "")),
                unit_number=str(meta.get("unit_number", "")),
                unit_title=str(meta.get("unit_title", "")),
                part=str(meta.get("part", "")),
                chapter=str(meta.get("chapter", "")),
                page_number=int(meta.get("page_number") or 0),
                page_end=int(meta.get("page_end") or meta.get("page_number") or 0),
                rrf_score=ctx.rrf_score,
                vector_score=ctx.vector_score,
                bm25_score=ctx.bm25_score,
                excerpt=ctx.child_excerpt[:350],
                full_text=ctx.text,
            )
        )
    return citations


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    vs = get_vector_store()
    bm25 = get_bm25_index()
    llm = get_llm_client()
    docs = vs.list_documents_summary()
    return HealthResponse(
        status="ok",
        embedding_model=settings.embedding_model,
        embedding_dimension=settings.embedding_dimension,
        llm_model=settings.groq_model,
        llm_configured=llm.is_configured,
        child_chunks_indexed=vs.count(),
        parent_chunks_indexed=vs.parent_count(),
        bm25_chunks_indexed=bm25.count(),
        documents_count=len(docs),
    )


@router.get("/documents", response_model=List[DocumentSummary])
def list_documents() -> List[DocumentSummary]:
    vs = get_vector_store()
    return [DocumentSummary(**d) for d in vs.list_documents_summary()]


@router.post("/ingest")
def trigger_ingestion(payload: IngestRequest) -> Dict[str, Any]:
    global _vector_store, _bm25_index, _retriever
    try:
        result = run_ingestion(force_rebuild=payload.force_rebuild)
        # Refresh singletons
        _vector_store = LegalVectorStore()
        _bm25_index = BM25LegalIndex()
        _retriever = HybridLegalRetriever(vector_store=_vector_store, bm25_index=_bm25_index)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@router.post("/query", response_model=QueryResponse)
def query_legal_rag(payload: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    vs = get_vector_store()
    if vs.count() == 0:
        raise HTTPException(
            status_code=503,
            detail="Vector database is empty. Please run document ingestion first.",
        )

    llm = get_llm_client()
    history_dicts = [m.model_dump() for m in payload.history]
    search_query = llm.contextualize_query(clean_query, history_dicts) if history_dicts else clean_query

    explicit_filters = payload.filters.model_dump(exclude_none=True) if payload.filters else None
    contexts, signals = get_retriever().retrieve(
        query=search_query,
        top_k=payload.top_k,
        similarity_threshold=payload.similarity_threshold,
        explicit_filters=explicit_filters,
        mode=payload.retrieval_mode,
    )

    citations = _contexts_to_citations(contexts)
    try:
        answer = llm.generate_answer(clean_query, contexts, history=history_dicts)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Groq LLM error: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return QueryResponse(
        answer=answer,
        rewritten_query=search_query,
        citations=citations,
        detected_signals={
            "sections": signals.section_numbers,
            "articles": signals.article_numbers,
            "acts": signals.act_shorts,
            "chapters": signals.chapter_refs,
            "pages": signals.page_numbers,
        },
        latency_ms=latency_ms,
        insufficient_context=len(contexts) == 0,
    )


@router.post("/query/stream")
def stream_legal_rag(payload: QueryRequest) -> StreamingResponse:
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    vs = get_vector_store()
    if vs.count() == 0:
        raise HTTPException(
            status_code=503,
            detail="Vector database is empty. Please run document ingestion first.",
        )

    llm = get_llm_client()
    history_dicts = [m.model_dump() for m in payload.history]
    search_query = llm.contextualize_query(clean_query, history_dicts) if history_dicts else clean_query
    explicit_filters = payload.filters.model_dump(exclude_none=True) if payload.filters else None

    contexts, signals = get_retriever().retrieve(
        query=search_query,
        top_k=payload.top_k,
        similarity_threshold=payload.similarity_threshold,
        explicit_filters=explicit_filters,
        mode=payload.retrieval_mode,
    )
    citations = [c.model_dump() for c in _contexts_to_citations(contexts)]

    def event_stream() -> Iterator[str]:
        t0 = time.perf_counter()
        meta_event = {
            "type": "metadata",
            "rewritten_query": search_query,
            "citations": citations,
            "detected_signals": {
                "sections": signals.section_numbers,
                "articles": signals.article_numbers,
                "acts": signals.act_shorts,
                "chapters": signals.chapter_refs,
                "pages": signals.page_numbers,
            },
            "insufficient_context": len(contexts) == 0,
        }
        yield f"data: {json.dumps(meta_event)}\n\n"

        try:
            for token in llm.stream_answer(clean_query, contexts, history=history_dicts):
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            yield f"data: {json.dumps({'type': 'done', 'latency_ms': latency_ms})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
