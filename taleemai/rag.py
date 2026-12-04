"""Hybrid multilingual retrieval with a conservative lexical fallback."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config
from .ingest.embeddings import EmbeddingModel
from .ingest.extract import normalize_urdu
from .ingest.vector_store import ChromaVectorStore, FaissVectorStore

logger = logging.getLogger(__name__)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "what", "when", "where", "which", "who", "with", "why", "do", "does", "can",
    "ہے", "ہیں", "کا", "کی", "کے", "کو", "میں", "اور", "کیا", "یہ",
    "سے", "پر", "ایک", "وہ", "ہیں", "کب", "کہاں", "کیسے",
}


def _tokens(text: str) -> list[str]:
    """Tokenize English, Urdu-script, and Roman-Urdu terms."""
    normalized = normalize_urdu(unicodedata.normalize("NFKC", text)).casefold()
    return [
        token for token in re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
        if len(token) > 2 and token not in _STOP_WORDS
    ]


def _content_terms(text: str) -> set[str]:
    return {
        token for token in _tokens(text)
        if len(token) > 2 and token not in _STOP_WORDS
    }


def _records_from_curriculum(
    lesson: dict[str, Any], curriculum: dict[str, Any]
) -> list[dict[str, Any]]:
    topic = curriculum["topics"][lesson["topic"]]
    records = []
    for language, field in (("en", "text_en"), ("ur", "text_ur")):
        body = lesson.get(field, "")
        if not body:
            continue
        records.append({
            "id": lesson["id"] if language == "en" else f"{lesson['id']}:{language}",
            "chunk_id": f"{lesson['id']}:{language}",
            "text": " ".join([body, lesson.get("keywords", "")]),
            "text_en": body if language == "en" else "",
            "text_ur": body if language == "ur" else "",
            "source": lesson.get("source", curriculum.get("source", "")),
            "topic": lesson["topic"],
            "subject": lesson.get("subject", topic.get("subject", "")),
            "grade": lesson.get("grade", topic.get("grade", "")),
            "language": language,
            "page_start": 1,
            "keywords": lesson.get("keywords", ""),
        })
    return records


def _record_from_index(record: dict[str, Any], default_source: str) -> dict[str, Any]:
    metadata = record["metadata"]
    text = record["text"]
    language = metadata.get("language", "en")
    return {
        **metadata,
        "id": metadata.get("lesson_id", record["chunk_id"]),
        "chunk_id": record["chunk_id"],
        "text": text,
        "text_en": metadata.get("text_en") or (text if language != "ur" else ""),
        "text_ur": metadata.get("text_ur") or (text if language == "ur" else ""),
        "source": metadata.get("source", default_source),
        "topic": metadata.get("topic", ""),
        "subject": metadata.get("subject", ""),
        "grade": metadata.get("grade", ""),
        "language": language,
        "page_start": metadata.get("page_start", 1),
        "keywords": metadata.get("keywords", ""),
    }


def is_textbook(chunk: dict[str, Any]) -> bool:
    """True for chunks ingested from a manifest PDF; lesson notes have no source_grade."""
    return chunk.get("source_grade") not in (None, "")


class Retriever:
    """Search indexed curriculum with hybrid ranking and calibrated grounding."""

    def __init__(self, vector_store: Any = None, embedder: Any = None):
        data = json.loads((config.DATA / "curriculum.json").read_text(encoding="utf-8"))
        self.default_source = data["source"]
        self.chunks = [
            record
            for lesson in data["lessons"]
            for record in _records_from_curriculum(lesson, data)
        ]
        self.vector_store = vector_store
        self.embedder = embedder
        self.mode = "lexical-fallback"
        self._hybrid_attempted = False

        if self.vector_store is None:
            index_path = (
                config.FAISS_PATH
                if config.INGEST_VECTOR_BACKEND == "faiss"
                else config.CHROMA_PATH
            )
            if index_path.exists():
                try:
                    if config.INGEST_VECTOR_BACKEND == "faiss":
                        self.vector_store = FaissVectorStore(config.FAISS_PATH)
                    else:
                        self.vector_store = ChromaVectorStore(config.CHROMA_PATH)
                except Exception as exc:
                    logger.warning("Dense retrieval unavailable; using TF-IDF: %s", exc)
            else:
                logger.warning("Vector index is missing; using TF-IDF retrieval")

        if self.vector_store is not None:
            try:
                indexed = self.vector_store.get_all()
                if indexed:
                    self.chunks = [
                        _record_from_index(row, self.default_source) for row in indexed
                    ]
                    self.embedder = self.embedder or EmbeddingModel(config.INGEST_EMBEDDING_MODEL)
                    self.mode = "hybrid"
                else:
                    logger.warning("Vector index is empty; using TF-IDF retrieval")
            except Exception as exc:
                logger.warning("Could not read vector index; using TF-IDF: %s", exc)
                self.vector_store = None

        self._chunk_texts = [self._corpus_text(chunk) for chunk in self.chunks]
        self.vec = TfidfVectorizer(
            tokenizer=_tokens,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.mat = self.vec.fit_transform(self._chunk_texts)
        self._bm25 = None
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([_tokens(text) for text in self._chunk_texts])
        except ImportError as exc:
            logger.warning("BM25 unavailable; using TF-IDF ranking: %s", exc)

    @staticmethod
    def _corpus_text(chunk: dict[str, Any]) -> str:
        return " ".join(
            value for value in (
                chunk.get("text", ""),
                chunk.get("text_en", ""),
                chunk.get("text_ur", ""),
                chunk.get("keywords", ""),
            ) if value
        )

    @staticmethod
    def _filters(
        topic: str | None,
        subject: str | None,
        grade: int | str | None,
        language: str | None,
    ) -> dict[str, Any]:
        filters = {}
        for key, value in (
            ("topic", topic),
            ("subject", subject),
            ("grade", grade),
            ("language", language),
        ):
            if value is not None:
                if key == "language":
                    value = str(value).strip().lower()
                filters[key] = value
        return filters

    def _matches_filters(self, chunk: dict[str, Any], filters: dict[str, Any]) -> bool:
        titles = getattr(self, "_titles", None)
        # Only textbook chunks (they carry the manifest's source_grade) are restricted;
        # curated lesson notes are always allowed.
        if titles is not None and is_textbook(chunk) and chunk.get("source_title") not in titles:
            return False
        return all(chunk.get(key) == value for key, value in filters.items())

    def _coverage(self, query: str, chunk: dict[str, Any]) -> float:
        terms = _content_terms(query)
        if not terms:
            return 0.0
        content = _content_terms(self._corpus_text(chunk))
        return len(terms & content) / len(terms)

    def _grounding(
        self,
        score: float,
        coverage: float,
        margin: float,
        *,
        lexical: bool,
        is_top: bool,
    ) -> tuple[bool, str]:
        if lexical:
            min_score = config.LEXICAL_MIN_SIMILARITY
            min_coverage = config.LEXICAL_MIN_QUERY_TERM_COVERAGE
        else:
            min_score = config.MIN_DENSE_SIMILARITY
            min_coverage = config.MIN_QUERY_TERM_COVERAGE
        if score < min_score:
            return False, f"similarity {score:.3f} is below {min_score:.3f}"
        if coverage >= min_coverage:
            return True, "similarity and query-term coverage passed"
        if lexical:
            return False, f"query-term coverage {coverage:.3f} is below {min_coverage:.3f}"
        if is_top and margin >= config.MIN_MARGIN:
            return True, "similarity and top-result margin passed"
        return False, f"query-term coverage {coverage:.3f} is below {min_coverage:.3f}"

    def _lexical_search(
        self,
        query: str,
        filters: dict[str, Any],
        k: int,
    ) -> list[dict[str, Any]]:
        sims = cosine_similarity(self.vec.transform([query]), self.mat)[0]
        selected = [
            (index, float(score))
            for index, (chunk, score) in enumerate(zip(self.chunks, sims))
            if self._matches_filters(chunk, filters)
        ]
        selected.sort(key=lambda pair: pair[1], reverse=True)
        top_scores = [score for _, score in selected[:2]]
        margin = top_scores[0] - top_scores[1] if len(top_scores) > 1 else top_scores[0] if top_scores else 0.0
        hits = []
        for rank, (index, score) in enumerate(selected[:k]):
            chunk = self.chunks[index]
            coverage = self._coverage(query, chunk)
            grounded, reason = self._grounding(
                score, coverage, margin, lexical=True, is_top=rank == 0
            )
            hits.append(self._result(chunk, score, score, coverage, margin, grounded, reason))
        return hits

    def _hybrid_search(
        self,
        query: str,
        filters: dict[str, Any],
        k: int,
    ) -> list[dict[str, Any]]:
        query_embedding = self.embedder.encode_queries([query])[0]
        where = None
        if filters:
            if isinstance(self.vector_store, FaissVectorStore):
                where = filters
            else:
                conditions = [{key: value} for key, value in filters.items()]
                where = conditions[0] if len(conditions) == 1 else {"$and": conditions}
        dense_hits = self.vector_store.query(
            query_embedding,
            k=max(k * 4, 20),
            filters=where,
        )
        chunk_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        dense_hits = [
            hit for hit in dense_hits
            if hit["chunk_id"] not in chunk_by_id
            or self._matches_filters(chunk_by_id[hit["chunk_id"]], filters)
        ]
        dense_by_id = {hit["chunk_id"]: hit for hit in dense_hits}

        allowed = [
            index for index, chunk in enumerate(self.chunks)
            if self._matches_filters(chunk, filters)
        ]
        if self._bm25 is not None:
            scores = self._bm25.get_scores(_tokens(query))
            bm25_order = sorted(allowed, key=lambda index: scores[index], reverse=True)
        else:
            scores = cosine_similarity(self.vec.transform([query]), self.mat)[0]
            bm25_order = sorted(allowed, key=lambda index: scores[index], reverse=True)
        bm25_rank = {
            self.chunks[index]["chunk_id"]: rank
            for rank, index in enumerate(bm25_order, start=1)
        }
        chunk_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        candidates = set(dense_by_id) | set(bm25_rank)
        rrf_k = 60
        ranked = sorted(
            candidates,
            key=lambda chunk_id: (
                1 / (rrf_k + (next(
                    (rank for rank, hit in enumerate(dense_hits, start=1)
                     if hit["chunk_id"] == chunk_id),
                    rrf_k + 1,
                )))
                + 1 / (rrf_k + bm25_rank.get(chunk_id, rrf_k + 1))
            ),
            reverse=True,
        )
        dense_scores = sorted(
            (float(hit["score"]) for hit in dense_hits), reverse=True
        )
        margin = dense_scores[0] - dense_scores[1] if len(dense_scores) > 1 else dense_scores[0] if dense_scores else 0.0
        dense_rank = {hit["chunk_id"]: rank for rank, hit in enumerate(dense_hits)}
        results = []
        for chunk_id in ranked[:k]:
            chunk = chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            dense_score = float(dense_by_id.get(chunk_id, {}).get("score", 0.0))
            coverage = self._coverage(query, chunk)
            grounded, reason = self._grounding(
                dense_score,
                coverage,
                margin,
                lexical=False,
                is_top=dense_rank.get(chunk_id) == 0,
            )
            rrf_score = (
                1 / (rrf_k + dense_rank[chunk_id] + 1)
                if chunk_id in dense_rank else 0
            ) + (
                1 / (rrf_k + bm25_rank[chunk_id])
                if chunk_id in bm25_rank else 0
            )
            results.append(
                self._result(chunk, rrf_score, dense_score, coverage, margin, grounded, reason)
            )
        return results

    @staticmethod
    def _result(
        chunk: dict[str, Any],
        score: float,
        dense_score: float,
        coverage: float,
        margin: float,
        grounded: bool,
        reason: str,
    ) -> dict[str, Any]:
        return {
            "id": chunk["id"],
            "text_en": chunk.get("text_en", ""),
            "text_ur": chunk.get("text_ur", ""),
            "source": chunk.get("source", ""),
            "score": float(score),
            "topic": chunk.get("topic", ""),
            "subject": chunk.get("subject", ""),
            "grade": chunk.get("grade", ""),
            "page_start": chunk.get("page_start", 1),
            "language": chunk.get("language", ""),
            "chunk_id": chunk["chunk_id"],
            "source_title": chunk.get("source_title", ""),
            "source_grade": chunk.get("source_grade", ""),
            "grounded": grounded,
            "reason": reason,
            "dense_score": float(dense_score),
            "query_term_coverage": float(coverage),
            "margin": float(margin),
        }

    def search(
        self,
        query: str,
        topic: str | None = None,
        subject: str | None = None,
        k: int = 2,
        grade: int | str | None = None,
        language: str | None = None,
        source_titles: Any = None,
    ) -> list[dict[str, Any]]:
        """Return ranked hits and a grounded decision for each result.

        source_titles: optional allow-list of textbook chapters. Lesson notes (chunks
        without a source_grade) are always allowed.
        """
        filters = self._filters(topic, subject, grade, language)
        self._titles = None if source_titles is None else set(source_titles)
        if self.mode == "hybrid":
            try:
                return self._hybrid_search(query, filters, k)
            except Exception as exc:
                if not self._hybrid_attempted:
                    logger.warning("Dense retrieval failed; falling back to TF-IDF: %s", exc)
                    self._hybrid_attempted = True
                self.mode = "lexical-fallback"
        return self._lexical_search(query, filters, k)
