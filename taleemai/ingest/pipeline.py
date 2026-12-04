"""Manifest validation and end-to-end source ingestion."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunking import chunk_pages
from .extract import extract_pdf, normalize_urdu
from .tagging import assign_topics, topic_catalog

logger = logging.getLogger(__name__)
_REQUIRED_COLUMNS = {
    "file", "title", "publisher", "grade", "subject", "language",
    "license", "url", "retrieved_on", "approved_by",
}


@dataclass(frozen=True)
class IngestSummary:
    """Counts produced by one ingestion run."""

    files: int
    pages: int
    chunks: int
    flagged_pages: int
    review_queue_size: int


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    """Read and validate the source manifest before any source is processed."""
    manifest_path = Path(path)
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = _REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    invalid = [
        str(number)
        for number, row in enumerate(rows, start=2)
        if not (row.get("license") or "").strip()
        or not (row.get("approved_by") or "").strip()
    ]
    if invalid:
        raise ValueError(
            "Refusing to ingest manifest row(s) without license and approved_by: "
            + ", ".join(invalid)
        )
    for row in rows:
        if not (row.get("file") or "").strip():
            raise ValueError("Manifest contains a row without a file path")
        source_path = Path(row["file"])
        if not source_path.is_absolute():
            source_path = manifest_path.parent / source_path
        row["resolved_file"] = str(source_path.resolve())
        if not source_path.is_file():
            raise FileNotFoundError(f"Manifest PDF does not exist: {source_path}")
        if source_path.suffix.lower() != ".pdf":
            raise ValueError(f"Manifest source is not a PDF: {source_path}")
    return rows


def _language_code(value: str, text: str) -> str:
    language = value.strip().casefold()
    if language in {"ur", "urdu", "اردو"}:
        return "ur"
    if language in {"en", "english"}:
        return "en"
    if language:
        return "mixed"
    return "ur" if re.search(r"[\u0600-\u06ff]", text) else "en"


def _metadata_text_fields(text: str, language: str) -> tuple[str, str]:
    if language == "ur":
        return "", text
    if language == "en":
        return text, ""
    return text, text


def _pdf_chunks(
    row: dict[str, str],
    pages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    source_key = row["file"].replace("\\", "/")
    chunks = chunk_pages(pages, source_key)
    result = []
    for chunk in chunks:
        language = _language_code(row.get("language", ""), chunk["text"])
        text_en, text_ur = _metadata_text_fields(chunk["text"], language)
        result.append({
            **chunk,
            "text_en": text_en,
            "text_ur": text_ur,
            "source": (row.get("url") or "").strip() or (row.get("title") or "").strip(),
            "source_title": (row.get("title") or "").strip(),
            "publisher": (row.get("publisher") or "").strip(),
            "license": (row.get("license") or "").strip(),
            "grade": int(row["grade"]) if (row.get("grade") or "").strip().isdigit() else (row.get("grade") or "").strip(),
            "subject": (row.get("subject") or "").strip(),
            "language": language,
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "chunk_id": chunk["chunk_id"],
            "retrieved_on": (row.get("retrieved_on") or "").strip(),
            "approved_by": (row.get("approved_by") or "").strip(),
            "manifest_topic": (row.get("topic") or "").strip(),
        })
    return result


def curriculum_chunks(curriculum: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert both language variants of each lesson into tagged chunks."""
    catalog = topic_catalog(curriculum)
    chunks = []
    for lesson in curriculum.get("lessons", []):
        topic_id = lesson["topic"]
        topic = catalog[topic_id]
        for language, field in (("en", "text_en"), ("ur", "text_ur")):
            text = normalize_urdu(lesson.get(field, "").strip())
            if not text:
                continue
            stable_source = f"curriculum:{lesson['id']}:{language}"
            chunk_id = hashlib.sha256(
                f"{stable_source}\0{1}\0{0}".encode("utf-8")
            ).hexdigest()[:20]
            chunks.append({
                "chunk_id": chunk_id,
                "text": text,
                "text_en": text if language == "en" else "",
                "text_ur": text if language == "ur" else "",
                "source": lesson.get("source", curriculum.get("source", "")),
                "source_title": lesson.get("source", curriculum.get("source", "")),
                "publisher": lesson.get("publisher", ""),
                "license": lesson.get("license", ""),
                "topic": topic_id,
                "subject": lesson.get("subject", topic["subject"]),
                "grade": lesson.get("grade", topic["grade"]),
                "language": language,
                "page_start": 1,
                "page_end": 1,
                "topic_confidence": 1.0,
                "topic_match": "curriculum",
                "lesson_id": lesson["id"],
                "review_status": lesson.get("review_status", ""),
                "offset": 0,
                "heading": "",
                "keywords": lesson.get("keywords", ""),
            })
    return chunks


def tag_chunks(
    chunks: list[dict[str, Any]],
    curriculum: dict[str, Any],
    embedder: Any,
    catalog: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Use the manifest's ``topic`` column when given; auto-tag the rest.

    A PDF that is one chapter on one topic should name it in the manifest:
    chunk-level auto-tagging scatters such a chapter across unrelated topics.
    """
    auto = []
    for chunk in chunks:
        topic = chunk.pop("manifest_topic", "")
        if topic in catalog:
            chunk.update({"topic": topic, "topic_confidence": 1.0, "topic_match": "manifest"})
        else:
            auto.append(chunk)
    assign_topics(auto, curriculum, embedder)
    return chunks


EXCLUDE_VALUES = {"exclude", "skip", "none", "-"}


def read_review_decisions(
    path: str | Path, valid_topics: set[str]
) -> dict[str, str]:
    """Read reviewer topic assignments from a previous run's review queue.

    ``assigned_topic`` may be a topic ID from curriculum.json, or ``exclude`` to
    keep the chunk out of the index. Blank rows stay in the review queue.
    """
    review_path = Path(path)
    if not review_path.is_file():
        return {}
    decisions = {}
    invalid = []
    with review_path.open(encoding="utf-8-sig", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream), start=2):
            chunk_id = (row.get("chunk_id") or "").strip()
            value = (row.get("assigned_topic") or "").strip()
            if not chunk_id or not value:
                continue
            if value.casefold() in EXCLUDE_VALUES:
                decisions[chunk_id] = "exclude"
            elif value in valid_topics:
                decisions[chunk_id] = value
            else:
                invalid.append(f"row {number}: {value!r}")
    if invalid:
        raise ValueError(
            f"{review_path} has unknown assigned_topic value(s) ({'; '.join(invalid)}). "
            f"Use one of: {', '.join(sorted(valid_topics))}, or 'exclude'."
        )
    return decisions


def apply_review_decisions(
    chunks: list[dict[str, Any]],
    decisions: dict[str, str],
    catalog: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply manual topic decisions and align grade/subject with the topic.

    Retrieval filters lessons by the topic's curriculum grade and subject, so a
    tagged PDF chunk takes those values; the book's own labels are kept in
    ``source_grade`` and ``source_subject``. Returns (kept, excluded).
    """
    kept, excluded = [], []
    for chunk in chunks:
        decision = decisions.get(chunk["chunk_id"])
        if decision == "exclude":
            chunk.update({"topic": "", "topic_match": "excluded", "assigned_topic": "exclude"})
            excluded.append(chunk)
            continue
        if decision:
            chunk.update({
                "topic": decision,
                "topic_confidence": 1.0,
                "topic_match": "manual",
                "assigned_topic": decision,
            })
        topic = catalog.get(chunk.get("topic") or "")
        if topic:
            chunk.setdefault("source_grade", chunk.get("grade", ""))
            chunk.setdefault("source_subject", chunk.get("subject", ""))
            chunk["grade"] = topic["grade"]
            chunk["subject"] = topic["subject"]
        kept.append(chunk)
    return kept, excluded


def _write_review_queue(path: str | Path, chunks: list[dict[str, Any]]) -> None:
    """Write unresolved chunks plus earlier manual decisions (so they persist)."""
    fields = [
        "chunk_id", "source_title", "page_start", "page_end", "heading",
        "assigned_topic", "confidence", "text_preview",
    ]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for chunk in chunks:
            if chunk.get("topic_match") not in {"review", "manual", "excluded"}:
                continue
            writer.writerow({
                "chunk_id": chunk["chunk_id"],
                "source_title": chunk.get("source_title", ""),
                "page_start": chunk.get("page_start", ""),
                "page_end": chunk.get("page_end", ""),
                "heading": chunk.get("heading", ""),
                "assigned_topic": chunk.get("assigned_topic", ""),
                "confidence": f"{chunk.get('topic_confidence', 0):.4f}",
                "text_preview": chunk.get("text", "").replace("\n", " ")[:240],
            })


def ingest_sources(
    manifest_path: str | Path,
    store: Any,
    embedder: Any,
    *,
    curriculum_path: str | Path,
    review_queue_path: str | Path,
) -> IngestSummary:
    """Extract approved PDFs, add curriculum lessons, tag and upsert chunks."""
    rows = read_manifest(manifest_path)
    curriculum = json.loads(Path(curriculum_path).read_text(encoding="utf-8"))
    catalog = topic_catalog(curriculum)
    unknown = [
        f"row {number}: {row['topic'].strip()!r}"
        for number, row in enumerate(rows, start=2)
        if (row.get("topic") or "").strip() and row["topic"].strip() not in catalog
    ]
    if unknown:
        raise ValueError(
            f"Manifest has unknown topic value(s) ({'; '.join(unknown)}). "
            f"Use one of: {', '.join(sorted(catalog))}, or leave blank to auto-tag."
        )
    decisions = read_review_decisions(review_queue_path, set(catalog))
    pdf_chunks = []
    page_total = 0
    flagged_total = 0

    for row in rows:
        pages, ocr_pages = extract_pdf(row["resolved_file"])
        page_total += len(pages)
        flagged_total += len(ocr_pages)
        if ocr_pages:
            logger.warning(
                "PDF has pages requiring OCR",
                extra={"source": row["file"], "pages": ocr_pages},
            )
        pdf_chunks.extend(_pdf_chunks(row, pages))

    tagged_pdf_chunks, excluded_chunks = apply_review_decisions(
        tag_chunks(pdf_chunks, curriculum, embedder, catalog), decisions, catalog,
    )
    lesson_chunks = curriculum_chunks(curriculum)
    all_chunks = tagged_pdf_chunks + lesson_chunks
    embeddings = embedder.encode_passages([chunk["text"] for chunk in all_chunks])
    store.add(all_chunks, embeddings)
    _write_review_queue(review_queue_path, tagged_pdf_chunks + excluded_chunks)
    return IngestSummary(
        files=len(rows),
        pages=page_total,
        chunks=len(all_chunks),
        flagged_pages=flagged_total,
        review_queue_size=sum(
            1 for chunk in tagged_pdf_chunks if chunk.get("topic_match") == "review"
        ),
    )
