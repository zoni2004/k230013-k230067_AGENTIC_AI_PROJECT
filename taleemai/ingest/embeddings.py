"""Multilingual E5 embeddings for indexed passages and topic assignment."""

from __future__ import annotations

from typing import Sequence


class EmbeddingModel:
    """Lazy wrapper around a sentence-transformers E5 model."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode_passages(self, texts: Sequence[str]):
        """Encode document passages using the E5 passage prefix."""
        return self._load().encode(
            [f"passage: {text}" for text in texts],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def encode_queries(self, texts: Sequence[str]):
        """Encode search queries using the E5 query prefix."""
        return self._load().encode(
            [f"query: {text}" for text in texts],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
