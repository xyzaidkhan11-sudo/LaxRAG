"""Multilingual Sentence-Transformer embeddings (768-dimensional) via LangChain."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List

import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """Load and cache the 768-dim paraphrase-multilingual-mpnet-base-v2 model."""
    logger.info("Loading embedding model: %s on %s", settings.embedding_model, settings.embedding_device)
    model = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
    return model


def embed_texts(texts: List[str]) -> np.ndarray:
    """Compute normalized 768-d embeddings for a list of strings."""
    if not texts:
        return np.empty((0, settings.embedding_dimension), dtype=np.float32)
    model = get_embedding_model()
    vecs = model.embed_documents(texts)
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.shape[1] != settings.embedding_dimension:
        raise ValueError(
            f"Expected {settings.embedding_dimension}-dim embeddings, got {arr.shape[1]}"
        )
    return arr


def embed_query(query: str) -> List[float]:
    """Compute normalized 768-d embedding for a single query."""
    model = get_embedding_model()
    vec = model.embed_query(query)
    if len(vec) != settings.embedding_dimension:
        raise ValueError(
            f"Expected {settings.embedding_dimension}-dim query embedding, got {len(vec)}"
        )
    return vec
