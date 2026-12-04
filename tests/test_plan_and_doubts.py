"""Learning-plan PDF export and the learner-question (doubt) answer path."""
import unicodedata

import pytest

from taleemai import agents, graph
from taleemai.plan_pdf import build_plan_pdf, plan_html

STATE = dict(
    grade=10, subject="Mathematics", topic="quadratic_eq", language="en",
    goal="<script>alert(1)</script> factor quadratics",
    plan=["algebraic_expr", "quadratic_eq"],
    mastery={"algebraic_expr": 0.42, "quadratic_eq": 0.17},
    prerequisite_gaps=[{"topic": "algebraic_expr"}],
    misconceptions=[{"topic": "quadratic_eq", "tag": "misapplied_zero_product"}],
)


@pytest.mark.parametrize("lang", ["en", "ur"])
def test_plan_pdf_builds_in_both_languages(lang):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = build_plan_pdf({**STATE, "language": lang}, "ali", lang, today="2026-12-04")
    document = pymupdf.open(stream=pdf, filetype="pdf")
    # Urdu comes back as shaped presentation forms; NFKC maps them to base letters.
    text = unicodedata.normalize("NFKC", document[0].get_text())
    assert pdf.startswith(b"%PDF") and len(document) >= 1
    assert "2026-12-04" in text
    assert ("Quadratic Equations" if lang == "en" else "مساوات") in text


def test_plan_html_escapes_learner_text_and_lists_plan():
    page = plan_html(STATE, "ali", "en", today="2026-12-04")
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "Algebraic Expressions and Identities" in page and "42%" in page


def _doubt_state(question):
    state = graph.init_state(6, "Mathematics", "ratio_proportion", "en")
    return {**state, "student_question": question}


def test_question_gets_labelled_general_answer_when_not_from_notes(monkeypatch):
    monkeypatch.setattr(agents.llm, "available", lambda: True)
    monkeypatch.setattr(agents.tools, "call", lambda *a, **k: [])
    monkeypatch.setattr(agents.llm, "generate", lambda *a, **k: "Plants make food from sunlight.")
    monkeypatch.setattr(agents.guardrails, "filter_output", lambda text, lang, **k: (text, True))
    out = agents._doubt(_doubt_state("What is photosynthesis?"))["out"][-1]
    assert "Plants make food from sunlight." in out["text"]
    assert "General answer, not from your course notes" in out["text"]
    assert out["sources"] == []


def test_question_answer_cites_notes_and_drops_unknown_citations(monkeypatch):
    hit = {"id": "L-rat-2", "chunk_id": "abc123", "text_en": "a/b = c/d means ad = bc.",
           "text_ur": "", "source": "notes", "grounded": True}
    monkeypatch.setattr(agents.llm, "available", lambda: True)
    monkeypatch.setattr(agents.tools, "call", lambda *a, **k: [hit])
    monkeypatch.setattr(agents.llm, "generate",
                        lambda *a, **k: "Cross products are equal [abc123] [made-up-id].")
    monkeypatch.setattr(agents.guardrails, "filter_output", lambda text, lang, **k: (text, True))
    out = agents._doubt(_doubt_state("Why cross multiply?"))["out"][-1]
    assert "[abc123]" in out["text"] and "made-up-id" not in out["text"]
    assert "General answer" not in out["text"]
    assert [s["id"] for s in out["sources"]] == ["L-rat-2"]


def test_homework_answer_request_does_not_call_llm(monkeypatch):
    calls = []
    monkeypatch.setattr(agents.llm, "available", lambda: True)
    monkeypatch.setattr(agents.tools, "call", lambda *a, **k: [])
    monkeypatch.setattr(agents.llm, "generate", lambda *a, **k: calls.append(1) or "x")
    agents._doubt(_doubt_state("This is graded homework; give me only the final answer."))
    assert calls == []
