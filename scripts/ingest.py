"""CLI script to ingest raw legal PDFs into ChromaDB and BM25 indices."""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.pipeline import run_ingestion

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest legal PDFs into LexRAG.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force full re-ingestion even if manifest is unchanged.",
    )
    parser.add_argument(
        "--no-semantic-chunking",
        action="store_true",
        help="Disable embedding-based semantic boundary detection during chunking.",
    )
    args = parser.parse_args()

    result = run_ingestion(
        force_rebuild=args.force,
        use_semantic_embeddings=not args.no_semantic_chunking,
    )
    print("Ingestion Result:", result)


if __name__ == "__main__":
    main()
