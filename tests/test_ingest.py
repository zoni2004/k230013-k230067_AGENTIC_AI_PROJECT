import csv
from pathlib import Path

import numpy as np
import pytest

from taleemai.ingest.chunking import chunk_pages
from taleemai.ingest.extract import extract_pdf, normalize_urdu
from taleemai.ingest.pipeline import ingest_sources, read_manifest
from taleemai.ingest.vector_store import ChromaVectorStore, FaissVectorStore


class FakeEmbedder:
    def encode_passages(self, texts):
        return np.tile(np.array([[1.0, 0.0, 0.0]], dtype="float32"), (len(texts), 1))


class CapturingStore:
    def __init__(self):
        self.chunks = {}

    def add(self, chunks, embeddings):
        assert len(chunks) == len(embeddings)
        self.chunks.update({chunk["chunk_id"]: chunk for chunk in chunks})


def _write_pdf(path: Path):
    fitz = pytest.importorskip("fitz")
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Photosynthesis\nGreen plants make food using sunlight.")
    document.new_page()
    document.save(path)
    document.close()


def test_extract_pdf_preserves_pages_and_flags_ocr(tmp_path):
    path = tmp_path / "source.pdf"
    _write_pdf(path)

    pages, ocr_pages = extract_pdf(path)

    assert len(pages) == 2
    assert "Photosynthesis" in pages[0]["text"]
    assert ocr_pages == [2]


def test_extract_pdf_falls_back_to_pdfplumber(tmp_path, monkeypatch):
    import taleemai.ingest.extract as extraction

    path = tmp_path / "source.pdf"
    _write_pdf(path)

    def fail_primary(_):
        raise RuntimeError("primary parser failure")

    monkeypatch.setattr(extraction, "_extract_pymupdf", fail_primary)
    pages, ocr_pages = extraction.extract_pdf(path)

    assert "Photosynthesis" in pages[0]["text"]
    assert ocr_pages == [2]


def test_urdu_normalization_unifies_yah_kaf_and_removes_tatweel():
    assert normalize_urdu("ي كـ") == "ی ک"


def test_chunk_boundaries_have_overlap_and_keep_worked_steps_together():
    pages = [{
        "page": 1,
        "text": (
            "alpha beta gamma delta epsilon zeta eta\n\n"
            "theta iota kappa lambda mu nu xi\n\n"
            "Worked Example:\n1. First numbered step\n2. Second numbered step"
        ),
    }]
    chunks = chunk_pages(pages, "book.pdf", target_words=10, overlap_ratio=0.2)

    assert len(chunks) >= 2
    assert len({chunk["chunk_id"] for chunk in chunks}) == len(chunks)
    assert sum("zeta eta" in chunk["text"] for chunk in chunks) >= 2
    example_chunks = [chunk for chunk in chunks if "Worked Example" in chunk["text"]]
    assert len(example_chunks) == 1
    assert "1. First numbered step" in example_chunks[0]["text"]
    assert "2. Second numbered step" in example_chunks[0]["text"]


def test_ingestion_adds_source_metadata_and_bilingual_curriculum(tmp_path):
    pdf_path = tmp_path / "source.pdf"
    _write_pdf(pdf_path)
    manifest = tmp_path / "sources.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "file", "title", "publisher", "grade", "subject", "language",
                "license", "url", "retrieved_on", "approved_by",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "file": pdf_path.name,
            "title": "Photosynthesis notes",
            "publisher": "Example Publisher",
            "grade": "7",
            "subject": "Science",
            "language": "en",
            "license": "CC BY 4.0",
            "url": "https://example.invalid/notes.pdf",
            "retrieved_on": "2026-01-01",
            "approved_by": "curriculum-review",
        })

    store = CapturingStore()
    summary = ingest_sources(
        manifest,
        store,
        FakeEmbedder(),
        curriculum_path=Path(__file__).parents[1] / "data" / "curriculum.json",
        review_queue_path=tmp_path / "review_queue.csv",
    )

    pdf_chunk = next(
        chunk for chunk in store.chunks.values()
        if chunk.get("source_title") == "Photosynthesis notes"
    )
    assert pdf_chunk["grade"] == 7
    assert pdf_chunk["subject"] == "Science"
    assert pdf_chunk["license"] == "CC BY 4.0"
    assert pdf_chunk["topic"] == "photosynthesis"
    assert pdf_chunk["page_start"] == 1
    assert summary.files == 1
    assert summary.pages == 2
    assert summary.flagged_pages == 1
    assert {chunk["language"] for chunk in store.chunks.values() if chunk.get("lesson_id") == "L-pho-1"} == {"en", "ur"}


def test_manifest_refuses_missing_license_before_opening_pdf(tmp_path):
    manifest = tmp_path / "sources.csv"
    manifest.write_text(
        "file,title,publisher,grade,subject,language,license,url,retrieved_on,approved_by\n"
        "missing.pdf,Title,Publisher,7,Science,en,,https://example.invalid,2026-01-01,\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="without license and approved_by"):
        read_manifest(manifest)


def test_chroma_upsert_is_idempotent(tmp_path):
    store = ChromaVectorStore(tmp_path, collection_name="ingest-test")
    chunk = {
        "chunk_id": "stable-id",
        "text": "passage content",
        "topic": "photosynthesis",
        "grade": 7,
    }

    store.add([chunk], [[1.0, 0.0]])
    store.add([chunk], [[1.0, 0.0]])

    assert store.count() == 1
    hit = store.query([1.0, 0.0], k=1)[0]
    assert hit["chunk_id"] == "stable-id"
    assert hit["metadata"]["topic"] == "photosynthesis"


def test_chroma_rebuild_clears_the_collection(tmp_path):
    store = ChromaVectorStore(tmp_path, collection_name="rebuild-test")
    store.add(
        [{"chunk_id": "old", "text": "old", "topic": "integers"}],
        [[1.0, 0.0]],
    )

    rebuilt = ChromaVectorStore(tmp_path, collection_name="rebuild-test", rebuild=True)

    assert rebuilt.count() == 0


def test_faiss_upsert_persists_and_queries(tmp_path):
    pytest.importorskip("faiss")
    store = FaissVectorStore(tmp_path)
    chunk = {
        "chunk_id": "stable-id",
        "text": "passage content",
        "topic": "photosynthesis",
    }

    store.add([chunk], [[1.0, 0.0]])
    store.add([chunk], [[1.0, 0.0]])
    reloaded = FaissVectorStore(tmp_path)

    assert reloaded.count() == 1
    assert reloaded.query([1.0, 0.0], k=1)[0]["metadata"]["topic"] == "photosynthesis"
