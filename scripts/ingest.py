"""Ingest approved PDF sources and curriculum lesson notes into a vector store."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taleemai import config
from taleemai.ingest.embeddings import EmbeddingModel
from taleemai.ingest.pipeline import ingest_sources
from taleemai.ingest.vector_store import ChromaVectorStore, FaissVectorStore


def main() -> int:
    """Run the ingestion CLI and print a concise summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(config.DATA / "sources.csv"))
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--backend",
        choices=("chroma", "faiss"),
        default=config.INGEST_VECTOR_BACKEND,
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        if args.backend == "chroma":
            store = ChromaVectorStore(config.CHROMA_PATH, rebuild=args.rebuild)
        else:
            store = FaissVectorStore(config.FAISS_PATH, rebuild=args.rebuild)
        embedder = EmbeddingModel(config.INGEST_EMBEDDING_MODEL)
        summary = ingest_sources(
            args.manifest,
            store,
            embedder,
            curriculum_path=config.DATA / "curriculum.json",
            review_queue_path=config.DATA / "review_queue.csv",
        )
    except Exception as exc:
        logging.error("Ingestion failed: %s", exc)
        return 1

    print(
        "Ingestion complete: "
        f"files={summary.files}, pages={summary.pages}, chunks={summary.chunks}, "
        f"flagged_pages={summary.flagged_pages}, "
        f"review_queue_size={summary.review_queue_size}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
