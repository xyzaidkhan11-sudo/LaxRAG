"""End-to-end document ingestion pipeline with manifest-based incremental caching."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List

from app.config import settings
from app.ingestion.chunker import ChildChunk, ParentChunk, create_hierarchical_chunks
from app.ingestion.hierarchy_parser import parse_legal_document
from app.ingestion.pdf_extractor import extract_pdf_pages
from app.retrieval.bm25_index import BM25LegalIndex
from app.retrieval.embeddings import embed_texts
from app.retrieval.vector_store import LegalVectorStore

logger = logging.getLogger(__name__)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(path: Path) -> Dict[str, str]:
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_manifest(path: Path, data: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_ingestion(
    raw_dir: Path = settings.raw_data_dir,
    force_rebuild: bool = False,
    use_semantic_embeddings: bool = True,
) -> Dict[str, object]:
    """Ingest all PDFs in `raw_dir` into ChromaDB, Parent Store, and BM25 Index.

    Skips regeneration if all PDFs match the saved ingestion manifest and stores exist.
    """
    raw_dir = Path(raw_dir)
    pdf_files = sorted(raw_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {raw_dir}")

    current_hashes = {p.name: _file_sha256(p) for p in pdf_files}
    vector_store = LegalVectorStore()
    bm25_index = BM25LegalIndex()

    saved_manifest = _load_manifest(settings.ingestion_manifest_path)
    if (
        not force_rebuild
        and saved_manifest == current_hashes
        and vector_store.count() > 0
        and bm25_index.count() > 0
    ):
        logger.info("Ingestion manifest unchanged (%d child chunks). Skipping regeneration.", vector_store.count())
        return {
            "status": "skipped",
            "reason": "already_ingested",
            "documents": len(pdf_files),
            "parent_chunks": vector_store.parent_count(),
            "child_chunks": vector_store.count(),
        }

    logger.info("Starting ingestion for %d PDF(s)...", len(pdf_files))
    vector_store.clear()

    all_parents: List[ParentChunk] = []
    all_children: List[ChildChunk] = []

    embed_fn = embed_texts if use_semantic_embeddings else None

    for pdf_path in pdf_files:
        pages = extract_pdf_pages(pdf_path)
        units = parse_legal_document(pages)
        parents, children = create_hierarchical_chunks(units, embed_fn=embed_fn)
        all_parents.extend(parents)
        all_children.extend(children)
        logger.info(
            "%s -> %d units, %d parent chunks, %d child chunks",
            pdf_path.name,
            len(units),
            len(parents),
            len(children),
        )

    vector_store.add_chunks(all_parents, all_children)
    bm25_index.build(all_children)
    _save_manifest(settings.ingestion_manifest_path, current_hashes)

    return {
        "status": "completed",
        "documents": len(pdf_files),
        "parent_chunks": len(all_parents),
        "child_chunks": len(all_children),
    }
