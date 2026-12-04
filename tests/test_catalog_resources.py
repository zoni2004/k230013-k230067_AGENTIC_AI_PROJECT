"""Which grade/subject/topic options are offered, which chapters a lesson cites,
on-topic practice checks, study resources and saved plans."""
import pytest

from taleemai import agents, catalog, config, resources, store
from taleemai.rag import Retriever

ROWS = (
    {"title": "Maths 6 Ratio", "grade": 6, "subject": "Mathematics", "topic": "ratio_proportion", "file": "a.pdf"},
    {"title": "Maths 7 Ratio", "grade": 7, "subject": "Mathematics", "topic": "ratio_proportion", "file": "b.pdf"},
    {"title": "Maths 6 Integers", "grade": 6, "subject": "Mathematics", "topic": "integers", "file": "c.pdf"},
    {"title": "Physics 10 Current", "grade": 10, "subject": "Science", "topic": "electricity", "file": "d.pdf"},
)


@pytest.fixture
def manifest(monkeypatch):
    monkeypatch.setattr(catalog, "sources", lambda: ROWS)
    catalog.offerings.cache_clear()
    yield
    catalog.offerings.cache_clear()


def test_only_ingested_combinations_are_offered(manifest):
    assert catalog.grades() == [6, 7, 10]
    assert catalog.subjects(10) == ["Science"]  # no Grade 10 maths source
    assert catalog.topics(6, "Mathematics") == ["integers", "ratio_proportion"]
    assert not catalog.offered("newton") and not catalog.offered("quadratic_eq")


def test_lessons_cite_the_book_for_their_grade(manifest):
    assert catalog.titles_for("ratio_proportion", 6) == ["Maths 6 Ratio"]
    assert catalog.titles_for("ratio_proportion", 7) == ["Maths 7 Ratio"]
    # a prerequisite only covered in an earlier book falls back to that book
    assert catalog.titles_for("integers", 7) == ["Maths 6 Integers"]
    assert catalog.titles_for("cells", 6) == []  # notes only
    assert catalog.best_grade("ratio_proportion", 9) == 7
    assert catalog.best_grade("integers", 10) == 6


def test_hidden_and_missing_manifest_rows_are_not_offered(tmp_path, monkeypatch):
    (tmp_path / "sources").mkdir()
    (tmp_path / "sources" / "ok.pdf").write_bytes(b"%PDF")
    (tmp_path / "sources" / "hidden.pdf").write_bytes(b"%PDF")
    manifest_file = tmp_path / "sources.csv"
    manifest_file.write_text(
        "file,title,grade,subject,topic,status\n"
        "sources/ok.pdf,Physics 10,10,Physics,electricity,active\n"
        "sources/hidden.pdf,Maths 10,10,Mathematics,quadratic_eq,hidden\n"
        "sources/missing.pdf,Maths 9,9,Mathematics,linear_eq,active\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(catalog, "MANIFEST", manifest_file)
    monkeypatch.setattr(config, "DATA", tmp_path)
    catalog.sources.cache_clear(); catalog.offerings.cache_clear()
    try:
        assert [row["title"] for row in catalog.sources()] == ["Physics 10"]
        assert catalog.offerings() == ((10, "Science", "electricity"),)
    finally:
        catalog.sources.cache_clear(); catalog.offerings.cache_clear()


def test_retriever_respects_the_chapter_allow_list():
    retriever = Retriever()
    retriever.chunks = [dict(c) for c in retriever.chunks]
    book = {**retriever.chunks[0], "chunk_id": "book-1", "id": "book-1",
            "source_title": "Maths 7 Ratio", "source_grade": "7"}
    assert retriever._matches_filters(book, {})
    retriever._titles = {"Maths 6 Ratio"}
    assert not retriever._matches_filters(book, {})
    note = {**retriever.chunks[0], "source_title": "Original note", "source_grade": None}
    assert retriever._matches_filters(note, {})  # notes are always allowed


def test_ocr_noise_is_not_used_but_notes_always_are():
    garbled = {"id": "x", "source_title": "Maths 10", "source_grade": "10", "text_en": "Se Pa ax? + bx +c=0,a40 (d) ax? + bx +c=0,a=0 h ? rs +4 @ 3 ' S , ( ) [ ] ‘@° b d ~ ~ ="}
    clean = {"id": "y", "source_title": "Maths 6", "source_grade": "6", "text_en": "A ratio compares two quantities of the same kind. "
             "We write the ratio of three to four as three to four and simplify it like a fraction."}
    assert not agents._readable(garbled)
    assert agents._readable(clean)
    note_id = next(iter(agents.LESSONS))
    assert agents._readable({"id": note_id, "text_en": "x"})


def _question(stem, answer):
    return agents.PracticeQuestion.model_validate({
        "q": {"en": stem, "ur": stem},
        "options": [{"t": {"en": answer, "ur": answer}, "ok": True, "m": None}]
        + [{"t": {"en": f"wrong {i}", "ur": f"wrong {i}"}, "ok": False, "m": "guessing"} for i in range(3)],
        "hint": {"en": "h", "ur": "h"}, "explain": {"en": "e", "ur": "e"}, "difficulty": 1,
    })


def test_generated_questions_must_match_the_topic():
    on = _question("Plants use sunlight, water and carbon dioxide to make glucose. What gas do they release?", "Oxygen")
    assert agents._on_topic(on, "photosynthesis")
    assert not agents._on_topic(on, "electricity")


def test_resources_links_and_preparation():
    links = resources.links("ratio_proportion", "en")
    assert links[0]["url"] == "https://en.wikipedia.org/wiki/Ratio"
    assert all(link["url"].startswith("https://") for link in links)
    assert "in+urdu" in resources.links("ratio_proportion", "ur")[-1]["url"]
    steps = resources.prepare("linear_eq", "en", {"integers": 0.2}, 7)
    assert steps[0].startswith("First review Integers")
    assert steps[-1].startswith("Aim for 85%")
    assert resources.plan_steps({"topic": "cells", "plan": []}) == ["cells"]


def test_saved_lessons_list_newest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "plans.sqlite"))
    store.save("a", {"topic": "cells"}, owner_id="u1")
    store.save("b", {"topic": "integers"}, owner_id="u1")
    store.save("c", {"topic": "atomic_structure"}, owner_id="u2")
    lessons = store.list_lessons("u1")
    assert [item["id"] for item in lessons] == ["b", "a"]
    assert lessons[0]["state"]["topic"] == "integers"
