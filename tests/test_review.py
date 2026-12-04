"""Teacher review sheet round trip and manual topic assignment during ingestion."""
import copy
import csv
import json
import pathlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from taleemai.ingest.pipeline import ingest_sources  # noqa: E402
from taleemai.review_sheet import NOT_APPLICABLE, apply_review, export_rows  # noqa: E402

CURRICULUM = json.loads((ROOT / "data" / "curriculum.json").read_text(encoding="utf-8"))


def _rows():
    return {row["row_id"]: row for row in export_rows(copy.deepcopy(CURRICULUM))}


def _lesson_rows(rows, lesson_id):
    return [row for rid, row in rows.items() if rid == f"lesson:{lesson_id}:text"]


# ---------------------------------------------------------------- review sheet
def test_export_covers_every_text_and_marks_language_neutral_options():
    rows = _rows()
    assert len([r for r in rows.values() if r["item_type"] == "lesson"]) == len(CURRICULUM["lessons"])
    assert len([r for r in rows.values() if r["item_type"] == "topic"]) == len(CURRICULUM["topics"])
    int1 = [r for rid, r in rows.items() if rid.startswith("question:int1:option:")]
    assert all(r["urdu"] == NOT_APPLICABLE for r in int1)
    assert sum(r["answer_key"] == "CORRECT ANSWER" for r in int1) == 1


def test_unfilled_sheet_changes_nothing():
    updated, report = apply_review(CURRICULUM, list(_rows().values()))
    assert updated == CURRICULUM
    assert report["items"] == {} and not report["errors"]


def test_approval_and_urdu_correction_mark_lesson_reviewed():
    rows = _rows()
    [row] = _lesson_rows(rows, "L-int-1")
    row.update(content_ok="yes", urdu_ok="no", corrected_urdu="نیا اردو متن", reviewer="T. Teacher")
    updated, report = apply_review(CURRICULUM, [row], reviewed_on="2026-12-05")
    lesson = next(l for l in updated["lessons"] if l["id"] == "L-int-1")
    assert lesson["text_ur"] == "نیا اردو متن"
    assert lesson["text_en"] == row["english"]
    assert lesson["review_status"] == "teacher_reviewed"
    assert lesson["reviewed_by"] == "T. Teacher" and lesson["reviewed_on"] == "2026-12-05"
    assert report["corrected"] == ["lesson:L-int-1:text"]
    assert CURRICULUM["lessons"][0].get("review_status") != "teacher_reviewed"  # input untouched


def test_wrong_without_fix_marks_question_needs_revision():
    rows = _rows()
    question_rows = [r for rid, r in rows.items() if rid.startswith("question:int1:")]
    for r in question_rows:
        r.update(content_ok="yes", urdu_ok="yes")
    question_rows[0].update(content_ok="no", comments="ambiguous wording")
    updated, report = apply_review(CURRICULUM, question_rows)
    question = next(q for q in updated["questions"] if q["id"] == "int1")
    assert question["review_status"] == "needs_revision"
    assert report["rejected"] == [question_rows[0]["row_id"]]


def test_language_neutral_option_can_gain_urdu():
    row = _rows()["question:int1:option:0"]
    row.update(content_ok="yes", corrected_urdu="دو")
    updated, _ = apply_review(CURRICULUM, [row])
    option = next(q for q in updated["questions"] if q["id"] == "int1")["options"][0]
    assert option["t"] == {"en": row["english"], "ur": "دو"}


def test_conflicts_bad_verdicts_and_duplicate_options_are_reported():
    rows = _rows()
    [stale] = _lesson_rows(rows, "L-int-1")
    stale.update(english="old text", content_ok="yes")
    bad = rows["question:int1:q"]
    bad.update(content_ok="maybe")
    dup = rows["question:int1:option:0"]
    dup.update(content_ok="yes", corrected_english=rows["question:int1:option:1"]["english"])
    _, report = apply_review(CURRICULUM, [stale, bad, dup])
    assert report["conflicts"] == ["lesson:L-int-1:text"]
    assert any("question:int1:q" in e for e in report["errors"])
    assert any("duplicate option" in e for e in report["errors"])


def test_xlsx_round_trip(tmp_path):
    pytest.importorskip("openpyxl")
    import apply_review_sheet
    import export_review_sheet

    path = tmp_path / "review.xlsx"
    export_review_sheet.write_xlsx(list(_rows().values()), path)
    back = apply_review_sheet.read_sheet(path)
    updated, report = apply_review(CURRICULUM, back)
    assert updated == CURRICULUM and not report["conflicts"] and not report["errors"]


# ---------------------------------------------------------------- manual topic assignment
class ZeroEmbedder:
    """Similarity 0 to every topic, so PDF chunks land in the review queue."""
    def encode_passages(self, texts):
        return np.zeros((len(texts), 3), dtype="float32")


class CapturingStore:
    def __init__(self):
        self.chunks = {}

    def add(self, chunks, embeddings):
        self.chunks.update({chunk["chunk_id"]: chunk for chunk in chunks})


def _setup(tmp_path, topic=None):
    fitz = pytest.importorskip("fitz")
    document = fitz.open()
    document.new_page().insert_text((72, 72), "Market day\nThe shop sells mangoes in boxes of twelve.")
    document.save(tmp_path / "book.pdf")
    document.close()
    manifest = tmp_path / "sources.csv"
    header = ["file", "title", "publisher", "grade", "subject", "language",
              "license", "url", "retrieved_on", "approved_by"]
    row = ["book.pdf", "Maths 7", "Board", "7", "Maths", "en",
           "CC BY 4.0", "https://example.invalid", "2026-01-01", "instructor"]
    if topic is not None:
        header.append("topic")
        row.append(topic)
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerow(row)
    return manifest, tmp_path / "review_queue.csv"


def _ingest(manifest, queue):
    store = CapturingStore()
    ingest_sources(manifest, store, ZeroEmbedder(),
                   curriculum_path=ROOT / "data" / "curriculum.json", review_queue_path=queue)
    pdf = [c for c in store.chunks.values() if c.get("source_title") == "Maths 7"]
    return pdf


def _set_queue(queue, value):
    with queue.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["assigned_topic"] = value
    with queue.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_review_queue_assignments_are_applied_and_persist(tmp_path):
    manifest, queue = _setup(tmp_path)
    [chunk] = _ingest(manifest, queue)
    assert chunk["topic"] == "" and chunk["topic_match"] == "review"

    _set_queue(queue, "ratio_proportion")
    [chunk] = _ingest(manifest, queue)
    assert chunk["topic"] == "ratio_proportion" and chunk["topic_match"] == "manual"
    # aligned with the topic so topic/grade-filtered retrieval finds it
    assert chunk["grade"] == 6 and chunk["subject"] == "Mathematics"
    assert chunk["source_grade"] == 7 and chunk["source_subject"] == "Maths"
    with queue.open(encoding="utf-8-sig") as stream:
        assert next(csv.DictReader(stream))["assigned_topic"] == "ratio_proportion"

    _set_queue(queue, "exclude")
    assert _ingest(manifest, queue) == []
    with queue.open(encoding="utf-8-sig") as stream:
        assert next(csv.DictReader(stream))["assigned_topic"] == "exclude"


def test_unknown_assigned_topic_fails_before_ingesting(tmp_path):
    manifest, queue = _setup(tmp_path)
    _ingest(manifest, queue)
    _set_queue(queue, "algebra_basics")
    with pytest.raises(ValueError, match="algebra_basics"):
        _ingest(manifest, queue)


# ---------------------------------------------------------------- manifest topic column
def test_manifest_topic_tags_every_chunk_and_review_queue_can_still_exclude(tmp_path):
    manifest, queue = _setup(tmp_path, topic="ratio_proportion")
    [chunk] = _ingest(manifest, queue)  # ZeroEmbedder would otherwise send it to review
    assert chunk["topic"] == "ratio_proportion" and chunk["topic_match"] == "manifest"
    assert chunk["grade"] == 6 and chunk["source_grade"] == 7

    with queue.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chunk_id", "assigned_topic"])
        writer.writerow([chunk["chunk_id"], "exclude"])
    assert _ingest(manifest, queue) == []


def test_unknown_manifest_topic_fails_before_ingesting(tmp_path):
    manifest, queue = _setup(tmp_path, topic="ratios")
    with pytest.raises(ValueError, match="ratios"):
        _ingest(manifest, queue)


# ---------------------------------------------------------------- chunking of OCR'd books
def test_ocr_fragments_are_not_headings_and_short_sections_merge():
    from taleemai.ingest.chunking import _is_heading, chunk_pages

    for fragment in ("A", "Gi)", "SS", "The", "Solution:", "Step I:"):
        assert not _is_heading(fragment), fragment
    for heading in ("Cytoplasm", "Factoring Method", "CURRENT ELECTRICITY", "Cell Wall"):
        assert _is_heading(heading), heading

    body = " ".join(["word"] * 80)
    pages = [{"page": 1, "text": f"Nucleus\nA small part.\n\nCell Wall\n{body}"}]
    [chunk] = chunk_pages(pages, "book.pdf", target_words=220)
    assert chunk["heading"] == "Nucleus"
    assert "Cell Wall" in chunk["text"] and "A small part." in chunk["text"]
