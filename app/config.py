"""Centralized configuration for the Legal RAG application."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Groq LLM
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_temperature: float = 0.1
    groq_max_tokens: int = 2048

    # Embeddings
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    embedding_dimension: int = 768
    embedding_device: str = "cpu"

    # Storage paths
    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_data_dir: Path = BASE_DIR / "data" / "processed"
    chroma_persist_dir: Path = BASE_DIR / "vectorstore"
    chroma_collection_name: str = "legal_child_chunks"

    # Retrieval settings
    default_top_k: int = 6
    similarity_threshold: float = 0.20
    rrf_k: int = 60
    bm25_weight: float = 0.45
    vector_weight: float = 0.55

    # Chunking settings
    child_chunk_size: int = 650
    child_chunk_overlap: int = 120
    parent_chunk_max_size: int = 2600
    semantic_similarity_threshold: float = 0.72

    # Server
    app_host: str = "127.0.0.1"
    app_port: int = 8000

    @property
    def parent_store_path(self) -> Path:
        return self.processed_data_dir / "parent_chunks.json"

    @property
    def bm25_index_path(self) -> Path:
        return self.processed_data_dir / "bm25_index.pkl"

    @property
    def ingestion_manifest_path(self) -> Path:
        return self.processed_data_dir / "ingestion_manifest.json"


settings = Settings()
