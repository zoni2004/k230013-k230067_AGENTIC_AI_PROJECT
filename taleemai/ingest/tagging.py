"""Curriculum-topic mapping for extracted chunks."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .extract import normalize_urdu


def topic_catalog(curriculum: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build topic names and keywords from the stable curriculum schema."""
    catalog = {}
    for topic_id, topic in curriculum["topics"].items():
        keywords = []
        for lesson in curriculum.get("lessons", []):
            if lesson.get("topic") == topic_id:
                keywords.extend(lesson.get("keywords", "").split())
        names = topic.get("name", {})
        catalog[topic_id] = {
            "subject": topic.get("subject", ""),
            "grade": topic.get("grade", ""),
            "names": [value for value in names.values() if value],
            "keywords": sorted(set(keywords)),
        }
    return catalog


def _heading_match(heading: str, catalog: dict[str, dict[str, Any]]) -> str | None:
    if not heading:
        return None
    normalized = normalize_urdu(heading).casefold()
    for topic_id, topic in catalog.items():
        candidates = topic["names"] + [topic_id.replace("_", " ")]
        for candidate in candidates:
            value = normalize_urdu(candidate).casefold()
            if value and (value in normalized or normalized in value):
                return topic_id

    heading_terms = {
        term for term in re.findall(r"\w+", normalized)
        if len(term) > 3
    }
    if not heading_terms:
        return None
    scores = {
        topic_id: len(
            heading_terms
            & {
                term
                for keyword in topic["keywords"]
                for term in re.findall(r"\w+", normalize_urdu(keyword).casefold())
                if len(term) > 3
            }
        )
        for topic_id, topic in catalog.items()
    }
    best_score = max(scores.values(), default=0)
    best_topics = [topic_id for topic_id, score in scores.items() if score == best_score]
    return best_topics[0] if best_score and len(best_topics) == 1 else None


def assign_topics(
    chunks: list[dict[str, Any]],
    curriculum: dict[str, Any],
    embedder: Any,
    confidence_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Assign topics by heading first, then multilingual embedding similarity."""
    catalog = topic_catalog(curriculum)
    topic_ids = list(catalog)
    topic_texts = [
        " ".join(catalog[topic_id]["names"] + catalog[topic_id]["keywords"])
        for topic_id in topic_ids
    ]
    topic_embeddings = (
        np.asarray(embedder.encode_passages(topic_texts), dtype="float32")
        if chunks and topic_texts
        else np.empty((0, 0), dtype="float32")
    )
    to_embed = []
    for chunk in chunks:
        heading_topic = _heading_match(chunk.get("heading", ""), catalog)
        if heading_topic:
            chunk.update({
                "topic": heading_topic,
                "topic_confidence": 1.0,
                "topic_match": "heading",
            })
            continue
        to_embed.append(chunk)

    chunk_embeddings = (
        np.asarray(
            embedder.encode_passages([chunk["text"] for chunk in to_embed]),
            dtype="float32",
        )
        if to_embed
        else np.empty((0, 0), dtype="float32")
    )
    for chunk, text_embedding in zip(to_embed, chunk_embeddings):
        scores = topic_embeddings @ text_embedding
        best_index = int(np.argmax(scores))
        confidence = max(0.0, float(scores[best_index]))
        if confidence >= confidence_threshold:
            topic_id = topic_ids[best_index]
            chunk.update({
                "topic": topic_id,
                "topic_confidence": confidence,
                "topic_match": "embedding",
            })
        else:
            chunk.update({
                "topic": "",
                "topic_confidence": confidence,
                "topic_match": "review",
            })
    return chunks
