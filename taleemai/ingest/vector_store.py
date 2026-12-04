"""Persistent ChromaDB and FAISS vector stores."""

from __future__ import annotations

import json
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence


class VectorStore(ABC):
    """Common interface for persistent vector indexes."""

    @abstractmethod
    def add(self, chunks: Sequence[dict[str, Any]], embeddings: Sequence[Sequence[float]]) -> None:
        """Upsert chunks by stable chunk ID."""

    @abstractmethod
    def query(
        self,
        embedding: Sequence[float],
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return nearest matching chunks and metadata."""

    @abstractmethod
    def count(self) -> int:
        """Return the number of indexed chunks."""


class ChromaVectorStore(VectorStore):
    """Persistent Chroma collection using cosine distance."""

    def __init__(
        self,
        path: str | Path,
        collection_name: str = "taleemai",
        rebuild: bool = False,
    ):
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("ChromaDB is unavailable; install chromadb") from exc

        self.client = chromadb.PersistentClient(path=str(path))
        if rebuild:
            if collection_name in {
                collection.name for collection in self.client.list_collections()
            }:
                self.client.delete_collection(collection_name)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: Sequence[dict[str, Any]], embeddings: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have one embedding")
        self.collection.upsert(
            ids=[chunk["chunk_id"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[
                {
                    key: value
                    for key, value in chunk.items()
                    if key not in {"chunk_id", "text"} and value is not None
                }
                for chunk in chunks
            ],
            embeddings=[list(map(float, row)) for row in embeddings],
        )

    def query(
        self,
        embedding: Sequence[float],
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        result = self.collection.query(
            query_embeddings=[list(map(float, embedding))],
            n_results=k,
            where=filters or None,
        )
        hits = []
        for index, chunk_id in enumerate(result["ids"][0]):
            metadata = result["metadatas"][0][index] or {}
            hits.append({
                "chunk_id": chunk_id,
                "text": result["documents"][0][index],
                "metadata": metadata,
                "score": 1.0 - float(result["distances"][0][index]),
            })
        return hits

    def count(self) -> int:
        return int(self.collection.count())

    def get_all(self) -> list[dict[str, Any]]:
        """Return all stored passages for BM25 indexing."""
        result = self.collection.get(include=["documents", "metadatas"])
        return [
            {
                "chunk_id": chunk_id,
                "text": result["documents"][index],
                "metadata": result["metadatas"][index] or {},
            }
            for index, chunk_id in enumerate(result["ids"])
        ]


class FaissVectorStore(VectorStore):
    """Persistent FAISS inner-product index with JSON metadata."""

    def __init__(self, path: str | Path, rebuild: bool = False):
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("FAISS is unavailable; install faiss-cpu") from exc
        self.faiss = faiss
        self.np = np
        self.path = Path(path)
        if rebuild and self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.index_file = self.path / "index.faiss"
        self.metadata_file = self.path / "chunks.json"
        self.records: dict[str, dict[str, Any]] = {}
        self.vectors: dict[str, Any] = {}
        self.index = None
        if self.index_file.exists() and self.metadata_file.exists():
            self.index = self.faiss.read_index(str(self.index_file))
            stored = json.loads(self.metadata_file.read_text(encoding="utf-8"))
            self.records = stored
            for position, chunk_id in enumerate(stored):
                self.vectors[chunk_id] = self.index.reconstruct(position)

    def add(self, chunks: Sequence[dict[str, Any]], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have one embedding")
        for chunk, embedding in zip(chunks, embeddings):
            chunk_id = chunk["chunk_id"]
            self.records[chunk_id] = {
                key: value for key, value in chunk.items() if key != "text"
            }
            self.records[chunk_id]["text"] = chunk["text"]
            vector = self.np.asarray(embedding, dtype="float32")
            norm = self.np.linalg.norm(vector)
            self.vectors[chunk_id] = vector / norm if norm else vector
        self._persist()

    def _persist(self) -> None:
        if not self.records:
            return
        ids = list(self.records)
        matrix = self.np.vstack([self.vectors[chunk_id] for chunk_id in ids]).astype("float32")
        index = self.faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self.faiss.write_index(index, str(self.index_file))
        temporary = self.metadata_file.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.records, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(self.metadata_file)
        self.index = index

    def query(
        self,
        embedding: Sequence[float],
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.records or k <= 0:
            return []
        vector = self.np.asarray(embedding, dtype="float32")
        norm = self.np.linalg.norm(vector)
        if norm:
            vector = vector / norm
        scores, indexes = self.index.search(vector.reshape(1, -1), len(self.records))
        ids = list(self.records)
        hits = []
        for score, index in zip(scores[0], indexes[0]):
            if index < 0:
                continue
            chunk_id = ids[int(index)]
            record = self.records[chunk_id]
            if filters and any(record.get(key) != value for key, value in filters.items()):
                continue
            hits.append({
                "chunk_id": chunk_id,
                "text": record["text"],
                "metadata": {key: value for key, value in record.items() if key != "text"},
                "score": float(score),
            })
            if len(hits) >= k:
                break
        return hits

    def count(self) -> int:
        return len(self.records)

    def get_all(self) -> list[dict[str, Any]]:
        """Return all stored passages for BM25 indexing."""
        return [
            {
                "chunk_id": chunk_id,
                "text": record["text"],
                "metadata": {key: value for key, value in record.items() if key != "text"},
            }
            for chunk_id, record in self.records.items()
        ]
