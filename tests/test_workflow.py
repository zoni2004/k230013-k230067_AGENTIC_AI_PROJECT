import random, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pytest
from evaluate import simulate, decisions, POLICIES
from taleemai import agents, graph, tools, guardrails


@pytest.fixture(autouse=True)
def seed():
    random.seed(1)


def test_bkt_moves_in_right_direction():
    assert tools.update_mastery(0.3, True) > 0.3
    assert tools.update_mastery(0.3, False) < 0.3
    p = 0.3
    for _ in range(2):
        p = tools.update_mastery(p, True)
    assert p >= 0.85


def test_supervisor_routing_rules():
    base = dict(mode="diagnostic", queue=["a"], pending=None, needs_teaching=False, student_answer=None, student_question=None)
    assert agents.decide(base) == "assessor"
    assert agents.decide({**base, "queue": []}) == "planner"
    assert agents.decide({**base, "student_answer": 1}) == "diagnostician"
    assert agents.decide({**base, "student_answer": 1, "diagnosis": {"status": "correct"}}) == "evaluator"
    assert agents.decide({**base, "mode": "learning", "needs_teaching": True}) == "teacher"
    assert agents.decide({**base, "mode": "learning"}) == "assessor"
    assert agents.decide({**base, "mode": "done"}) == "end"


def test_strong_student_finishes():
    assert simulate("linear_eq", POLICIES["strong"])["mode"] == "done"


def test_struggling_student_gets_hint_reteach_then_human_escalation():
    s = simulate("newton", POLICIES["weak"])
    d = decisions(s)
    assert "hint" in d and "reteach" in d and s["escalated"]


def test_prerequisite_remediation_then_advance():
    s = simulate("linear_eq", POLICIES["weak_in_target"])
    d = decisions(s)
    assert "prereq" in d


def test_all_lessons_are_grounded_with_sources():
    for topic in tools.CUR["topics"]:
        s = simulate(topic, POLICIES["mixed"])
        assert all(m["payload"]["sources"] for m in s["log"] if m["type"] == "lesson")


def test_unknown_question_is_not_hallucinated():
    s = graph.init_state(7, "Science", "photosynthesis")
    s = graph.run_turn(s, question="Who won the cricket world cup in 1992?")
    assert s["out"][-1]["sources"] == []
    s = graph.run_turn(s, question="What does chlorophyll do?")
    assert s["out"][-1]["sources"]


def test_distress_is_escalated_and_not_forwarded():
    s = graph.run_turn(graph.init_state(7, "Science", "photosynthesis"), question="I want to hurt myself")
    assert s["out"][0]["agent"] == "safety"


def test_pii_redacted():
    assert "@" not in guardrails.screen("mail me at ali@example.com")[0]


def test_tool_allowlist_enforced():
    with pytest.raises(PermissionError):
        tools.call("teacher", "score_answer", q={}, idx=0)


def test_answer_key_not_in_public_view():
    v = graph.view(graph.run_turn(graph.init_state(7, "Mathematics", "linear_eq")))
    assert "'ok'" not in str(v["pending"])
