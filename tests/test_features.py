"""Learning goal, persistent profile, escalation queue, teacher dashboard data, study instruments."""
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

import api
from evaluate import POLICIES, simulate
from taleemai import auth, config, graph, guardrails, notify, store, study, tools


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    random.seed(3)
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "features.sqlite"))
    monkeypatch.setattr(guardrails.llm, "available", lambda: False)
    monkeypatch.delenv("ESCALATION_WEBHOOK_URL", raising=False)


def _student(name="learner1"):
    return auth.register_student(name, "correct horse battery")


# ---------------------------------------------------------------- learning goal
def test_goal_is_redacted_and_shown_in_plan():
    s = graph.init_state(7, "Mathematics", "linear_eq", goal="get better at equations, mail me at a@b.com")
    assert "a@b.com" not in json.dumps(s)
    s = simulate_goal(s)
    plan_messages = [m["text"] for m in s["out"] if m["agent"] == "planner"]
    assert any("Your goal" in text and "equations" in text for text in plan_messages)
    assert graph.view(s)["goal"] == s["goal"]


def simulate_goal(s):
    s = graph.run_turn(s)
    while s["mode"] == "diagnostic" and s.get("pending"):
        s = graph.run_turn(s, answer=next(i for i, o in enumerate(s["pending"]["options"]) if not o["ok"]))
    return s


def test_goal_is_length_limited():
    s = graph.init_state(7, "Mathematics", "linear_eq", goal="x" * 1000)
    assert len(s["goal"]) <= graph.GOAL_MAX_CHARS


def test_unsafe_goal_holds_session_and_escalates():
    s = graph.init_state(7, "Science", "photosynthesis", goal="My father is hitting me right now.")
    assert s["safety_hold"] and s["goal"] is None and s["safety_escalations"]
    s = graph.run_turn(s)
    assert s["out"][0]["agent"] == "safety"


# ---------------------------------------------------------------- persistent learner profile
def test_profile_seeds_mastery_and_ignores_invalid_values():
    s = graph.init_state(
        7, "Mathematics", "linear_eq",
        profile={"mastery": {"integers": 0.9, "bogus": 0.5, "linear_eq": 7}},
    )
    assert s["mastery"] == {"integers": 0.9}


def test_profile_merges_sessions_latest_wins():
    user = _student()
    first = {**graph.init_state(6, "Mathematics", "integers"), "mastery": {"integers": 0.4},
             "misconceptions": [{"topic": "integers", "tag": "sign_error"}]}
    second = {**graph.init_state(7, "Mathematics", "linear_eq"), "mastery": {"integers": 0.9, "linear_eq": 0.5},
              "misconceptions": [{"topic": "integers", "tag": "sign_error"}]}
    store.save("s1", first, user["id"])
    store.save("s2", second, user["id"])
    profile = store.load_profile(user["id"])
    assert profile["mastery"] == {"integers": 0.9, "linear_eq": 0.5}
    assert profile["misconceptions"] == [{"topic": "integers", "tag": "sign_error", "count": 2}]
    assert profile["sessions"] == 2
    assert store.load_profile("someone-else")["mastery"] == {}


def test_strong_profile_skips_straight_to_completion():
    s = graph.init_state(6, "Mathematics", "integers", profile={"mastery": {"integers": 0.99}})
    s = graph.run_turn(s)
    # diagnostic still runs, but answering correctly keeps mastery high and the planner finishes
    while s["mode"] == "diagnostic" and s.get("pending"):
        s = graph.run_turn(s, answer=next(i for i, o in enumerate(s["pending"]["options"]) if o["ok"]))
    assert s["mode"] == "done"


# ---------------------------------------------------------------- escalation delivery
def test_academic_escalation_is_queued_once_and_can_be_resolved():
    user = _student()
    teacher = auth.provision_staff("teacher1", "correct horse battery", "teacher")
    s = simulate("linear_eq", POLICIES["weak"])
    assert s["escalated"]
    created = store.record_escalations(user["id"], "sess-1", s)
    assert [c["kind"] for c in created] == ["academic"]
    assert store.record_escalations(user["id"], "sess-1", s) == []  # idempotent
    [item] = store.list_escalations("open")
    assert item["student"] == "learner1" and item["topic"] in tools.CUR["topics"]
    assert store.update_escalation(item["id"], "resolved", teacher["id"])
    assert store.list_escalations("open") == []
    assert store.list_escalations("resolved")[0]["handled_by"] == "teacher1"
    assert store.verify_audit_chain()["valid"]


def test_safety_escalation_record_has_no_learner_text():
    user = _student()
    s = graph.run_turn(
        graph.init_state(7, "Science", "photosynthesis"),
        question="I am going to hurt myself tonight.",
    )
    store.record_escalations(user["id"], "sess-2", s)
    [item] = store.list_escalations("open")
    assert item["kind"] == "safety" and item["severity"] >= 2
    assert "hurt" not in json.dumps(item)


def test_webhook_payload_is_metadata_only(monkeypatch):
    sent = {}

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(request, timeout):
        sent["body"] = json.loads(request.data)
        return Response()

    monkeypatch.setenv("ESCALATION_WEBHOOK_URL", "https://hooks.example.test/x")
    monkeypatch.setattr(notify.urllib.request, "urlopen", fake_urlopen)
    assert notify.escalation_created({"id": 1, "kind": "safety", "topic": "cells",
                                      "categories": ["self_harm"], "severity": 3})
    assert set(sent["body"]) == {"event", "id", "kind", "topic", "categories", "severity", "action"}


def test_webhook_requires_https(monkeypatch):
    monkeypatch.setenv("ESCALATION_WEBHOOK_URL", "http://insecure.example.test")
    assert notify.escalation_created({"id": 1, "kind": "academic"}) is False


# ---------------------------------------------------------------- teacher overview
def test_class_summary_aggregates_students_only():
    a, b = _student("learner1"), _student("learner2")
    teacher = auth.provision_staff("teacher1", "correct horse battery", "teacher")
    store.save("a", {"topic": "integers", "mastery": {"integers": 0.9},
                     "misconceptions": [{"topic": "integers", "tag": "sign_error"}]}, a["id"])
    store.save("b", {"topic": "integers", "mastery": {"integers": 0.5},
                     "misconceptions": [{"topic": "integers", "tag": "sign_error"}]}, b["id"])
    store.save("t", {"topic": "integers", "mastery": {"integers": 0.0}}, teacher["id"])
    summary = store.class_summary()
    assert summary["learners"] == 2
    assert summary["topics"] == [{"topic": "integers", "learners": 2, "mean_mastery": 0.7, "mastered": 1}]
    assert summary["misconceptions"][0] == {"topic": "integers", "tag": "sign_error", "count": 2, "learners": 2}


# ---------------------------------------------------------------- study instruments
def test_sus_scoring():
    assert study.sus_score([5, 1] * 5) == 100
    assert study.sus_score([1, 5] * 5) == 0
    assert study.sus_score([3] * 10) == 50
    with pytest.raises(ValueError):
        study.sus_score([3] * 9)


def test_exam_covers_topic_and_prerequisite_and_scores():
    questions = study.exam_questions("linear_eq")
    assert {q["topic"] for q in questions} == {"linear_eq", "integers"}
    right = [next(i for i, o in enumerate(q["options"]) if o["ok"]) for q in questions]
    assert study.score_exam(questions, right) == (len(questions), len(questions))
    assert study.score_exam(questions, [None] * len(questions))[0] == 0


def test_summary_pairs_first_pre_with_last_post():
    data = {"assessments": [
        {"owner_id": "u1", "topic": "t", "kind": "pre", "score": 2, "total": 6},
        {"owner_id": "u1", "topic": "t", "kind": "post", "score": 3, "total": 6},
        {"owner_id": "u1", "topic": "t", "kind": "post", "score": 5, "total": 6},
        {"owner_id": "u2", "topic": "t", "kind": "pre", "score": 3, "total": 6},
    ], "usability": [{"sus_score": 70.0}, {"sus_score": 80.0}]}
    result = study.summarize(data)
    assert result["paired_tests"] == 1
    assert result["gain"]["mean"] == pytest.approx(0.5)
    assert result["sus"]["mean"] == 75.0


def test_holdout_questions_are_never_used_for_practice(monkeypatch):
    bank = [dict(q) for q in tools.CUR["questions"]]
    for q in bank:
        if q["topic"] == "integers" and q["id"] == "int1":
            q["holdout"] = True
    monkeypatch.setitem(tools.CUR, "questions", bank)
    for _ in range(30):
        assert tools.get_question("integers")["id"] != "int1"
        assert "int1" not in tools.diagnostic_queue("integers")
    assert [q["id"] for q in study.exam_questions("integers")] == ["int1"]


def test_bias_audit_runs_and_passes():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
    import evaluate_bias

    result = evaluate_bias.audit()
    assert result["items"] == len(tools.CUR["lessons"]) + len(tools.CUR["questions"])
    assert result["passed"]


# ---------------------------------------------------------------- API
def _client(monkeypatch):
    monkeypatch.setattr(config, "AUTH_JWT_SECRET", "test-secret-that-is-long-enough-for-jwt")
    monkeypatch.setattr(config, "AUTH_REGISTER_LIMIT", 50)
    monkeypatch.setattr(config, "API_REQUEST_LIMIT", 50)
    return TestClient(api.app)


def _headers(user):
    return {"Authorization": f"Bearer {auth.create_access_token(user)}"}


def test_api_goal_profile_study_and_teacher_routes(monkeypatch):
    client = _client(monkeypatch)
    student = _student()
    teacher = auth.provision_staff("teacher1", "correct horse battery", "teacher")
    hs, ht = _headers(student), _headers(teacher)

    r = client.post("/start", json={"topic": "linear_eq", "goal": "solve equations"}, headers=hs)
    assert r.status_code == 200 and r.json()["goal"] == "solve equations"
    assert client.get("/profile", headers=hs).status_code == 200

    exam = client.get("/study/test/linear_eq", headers=hs).json()
    assert all("ok" not in json.dumps(q) for q in exam["questions"])
    answers = [{"question_id": q["id"], "option_text": q["options"][0]} for q in exam["questions"]]
    r = client.post("/study/test", json={"topic": "linear_eq", "kind": "pre", "answers": answers}, headers=hs)
    assert r.status_code == 200 and r.json()["total"] == len(answers)
    r = client.post("/study/test", json={"topic": "linear_eq", "kind": "pre", "answers": answers[:1]}, headers=hs)
    assert r.status_code == 422
    assert client.post("/study/usability", json={"answers": [4, 2] * 5}, headers=hs).json()["sus_score"] == 75.0

    for path in ("/teacher/escalations", "/teacher/summary", "/teacher/study"):
        assert client.get(path, headers=hs).status_code == 403
        assert client.get(path, headers=ht).status_code == 200
    assert client.get("/teacher/summary", headers=ht).json()["learners"] == 1
    assert client.post("/teacher/escalations/999", json={"status": "resolved"}, headers=ht).status_code == 404
