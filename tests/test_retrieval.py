"""Tests for 768-d embeddings, regex legal signals, vector/BM25/hybrid retrieval, and metadata filters."""

from app.config import settings
from app.ingestion.pipeline import run_ingestion
from app.retrieval.bm25_index import BM25LegalIndex
from app.retrieval.embeddings import embed_query, embed_texts
from app.retrieval.hybrid_retriever import HybridLegalRetriever
from app.retrieval.legal_regex import extract_legal_query_signals
from app.retrieval.vector_store import LegalVectorStore


def test_embedding_dimension_is_768():
    vecs = embed_texts(["Section 103 punishment for murder under BNS 2023"])
    assert vecs.shape == (1, 768)
    qvec = embed_query("Article 21 right to life")
    assert len(qvec) == 768


def test_legal_regex_extraction():
    signals = extract_legal_query_signals(
        "What is the punishment under Section 103 of BNS 2023 and Article 21 of the Constitution on page 74?"
    )
    assert "103" in signals.section_numbers
    assert "21" in signals.article_numbers
    assert "BNS 2023" in signals.act_shorts
    assert "Constitution" in signals.act_shorts
    assert 74 in signals.page_numbers


def test_retrieval_modes_and_parent_child_expansion():
    vs = LegalVectorStore()
    bm25 = BM25LegalIndex()
    assert vs.count() > 0, "Vector store must be populated before running retrieval tests"
    assert bm25.count() > 0, "BM25 index must be populated before running retrieval tests"

    retriever = HybridLegalRetriever(vector_store=vs, bm25_index=bm25)

    # 1. Hybrid search
    hybrid_ctx, signals = retriever.retrieve(
        "What is the punishment for murder under Section 103 of BNS 2023?",
        top_k=5,
        mode="hybrid",
    )
    assert len(hybrid_ctx) > 0
    assert "103" in signals.section_numbers
    assert any(
        c.metadata.get("act_short") == "BNS 2023" and "103" in str(c.metadata.get("section_number", ""))
        for c in hybrid_ctx
    )
    # Parent text should be >= child excerpt
    assert len(hybrid_ctx[0].text) >= len(hybrid_ctx[0].child_excerpt)

    # 2. Vector-only search
    vec_ctx, _ = retriever.retrieve(
        "protection of life and personal liberty",
        top_k=4,
        mode="vector",
        explicit_filters={"act_short": "Constitution"},
    )
    assert len(vec_ctx) > 0
    assert all(c.metadata.get("act_short") == "Constitution" for c in vec_ctx)

    # 3. BM25-only search
    bm25_ctx, _ = retriever.retrieve(
        "electronic record admissible evidence Section 63",
        top_k=4,
        mode="bm25",
        explicit_filters={"act_short": "BSA 2023"},
    )
    assert len(bm25_ctx) > 0
    assert all(c.metadata.get("act_short") == "BSA 2023" for c in bm25_ctx)


def test_incremental_ingestion_skips_regeneration():
    res = run_ingestion(force_rebuild=False)
    assert res["status"] == "skipped"
    assert res["child_chunks"] > 0
