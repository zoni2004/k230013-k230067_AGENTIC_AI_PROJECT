import json
from types import SimpleNamespace

from pydantic import ValidationError

from taleemai import agents, config, diagnostics, graph, tools


def _question(question_id="q1", tag="sign_error", topic="integers"):
    return {
        "id": question_id,
        "topic": topic,
        "q": {"en": "Calculate the answer.", "ur": "جواب نکالیں۔"},
        "options": [
            {"ok": True, "t": {"en": "8", "ur": "8"}},
            {"ok": False, "m": tag, "t": {"en": "2", "ur": "2"}},
        ],
    }


def test_fixed_taxonomy_covers_curriculum_without_being_derived_from_it():
    curriculum_tags = {
        option["m"]
        for question in tools.CUR["questions"]
        for option in question["options"]
        if option.get("m")
    }

    assert curriculum_tags <= diagnostics.MISCONCEPTION_TAGS
    assert diagnostics.MISCONCEPTION_TAGS == frozenset(diagnostics.TAG_TO_CATEGORY)
    try:
        diagnostics.LLMHypothesis(
            tag="invented_label",
            evidence="x = 2",
            confidence=0.9,
        )
    except ValidationError:
        pass
    else:
        raise AssertionError("an LLM-created taxonomy label was accepted")


def test_sympy_step_analysis_separates_slips_and_error_models():
    slip = diagnostics.analyze_work("2 + 3 = 6")
    fraction_error = diagnostics.analyze_work("1/2 + 1/3 = 2/5")
    expansion_error = diagnostics.analyze_work("(x + 3)^2 = x^2 + 9")
    equation_error = diagnostics.analyze_work("x + 5 = 12\nx = 17")
    valid_steps = diagnostics.analyze_work("x + 5 = 12\nx = 7")

    assert slip["kind"] == "slip"
    assert slip["category"] == "arithmetic_slip"
    assert fraction_error["tag"] == "added_tops_and_bottoms"
    assert fraction_error["method"] == "sympy_error_model"
    assert expansion_error["tag"] == "dropped_middle_term"
    assert expansion_error["method"] == "sympy_error_model"
    assert equation_error["tag"] == "inverse_operation_error"
    assert equation_error["method"] == "sympy_step_equivalence"
    assert valid_steps is None


def test_stability_requires_same_pattern_across_distinct_questions():
    first = diagnostics.analyze_response(_question("q1"), 1)
    second = diagnostics.analyze_response(
        _question("q2"),
        1,
        history=[first],
    )

    assert first["status"] == "possible_misconception"
    assert second["status"] == "stable_misconception"
    assert second["stable"] is True


def test_low_confidence_correct_answer_is_marked_as_a_guess():
    result = diagnostics.analyze_response(
        _question(),
        0,
        confidence="low",
    )

    assert result["correct"] is True
    assert result["tag"] == "guessing"
    assert result["status"] == "guess_likely"
    assert result["guess_likely"] is True


def test_guessed_correct_answer_is_not_mastery_evidence():
    question = next(q for q in tools.CUR["questions"] if q["topic"] == "integers")
    answer_index = next(i for i, option in enumerate(question["options"]) if option["ok"])
    diagnosis = diagnostics.analyze_response(
        question,
        answer_index,
        confidence="low",
    )
    state = graph.init_state(7, "Mathematics", "integers")
    state.update(
        pending=question,
        student_answer=answer_index,
        diagnosis=diagnosis,
        mastery={"integers": config.PRIOR_MASTERY},
    )

    update = agents.evaluator(state)

    assert update["mastery"]["integers"] == config.PRIOR_MASTERY


def test_planner_records_unmet_prerequisite():
    state = graph.init_state(7, "Mathematics", "linear_eq")
    state["mastery"] = {"integers": 0.4, "linear_eq": 0.3}

    update = agents.planner(state)

    assert update["prerequisite_gaps"][0]["topic"] == "integers"
    assert update["prerequisite_gaps"][0]["for_topic"] == "linear_eq"
    assert update["plan"][0] == "integers"


def test_llm_is_only_used_after_deterministic_checks_and_receives_redacted_work(monkeypatch):
    seen = {}

    def generate(prompt, schema, system=None, session_id="default"):
        seen.update(prompt=prompt, schema=schema, session_id=session_id)
        return diagnostics.LLMHypothesis(
            tag="inverse_operation_error",
            evidence="x + 2 = 4",
            confidence=0.9,
        )

    monkeypatch.setattr(diagnostics.llm, "available", lambda: True)
    monkeypatch.setattr(diagnostics.llm, "generate_json", generate)
    custom = _question(tag=None)
    result = diagnostics.analyze_response(
        custom,
        1,
        work="x + 2 = 4; email learner@example.com",
        session_id="diagnostic-session",
    )

    assert seen["schema"] is diagnostics.LLMHypothesis
    assert seen["session_id"] == "diagnostic-session"
    assert "learner@example.com" not in seen["prompt"]
    assert "[redacted_email]" in seen["prompt"].casefold()
    assert result["method"] == "llm_last_resort"
    assert result["tag"] == "inverse_operation_error"

    monkeypatch.setattr(
        diagnostics.llm,
        "generate_json",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("LLM must not run when a fixed option tag matches")
        ),
    )
    tagged = diagnostics.analyze_response(_question(), 1, work="No solvable steps.")
    assert tagged["method"] == "fixed_option_taxonomy"


def test_prerequisite_gaps_use_mastery_threshold_and_prior():
    topic = "linear_eq"
    below = diagnostics.find_prerequisite_gaps(
        tools.CUR["topics"],
        topic,
        {"integers": config.MASTERY_THRESHOLD - 0.01},
        config.MASTERY_THRESHOLD,
        config.PRIOR_MASTERY,
    )
    above = diagnostics.find_prerequisite_gaps(
        tools.CUR["topics"],
        topic,
        {"integers": config.MASTERY_THRESHOLD},
        config.MASTERY_THRESHOLD,
        config.PRIOR_MASTERY,
    )

    assert below == [{
        "topic": "integers",
        "for_topic": topic,
        "mastery": config.MASTERY_THRESHOLD - 0.01,
        "threshold": config.MASTERY_THRESHOLD,
    }]
    assert above == []


def test_work_is_redacted_and_cleared_after_diagnosis(monkeypatch):
    monkeypatch.setattr(graph.guardrails.llm, "available", lambda: False)

    def invoke(state):
        return {**state, **agents.diagnostician(state)}

    monkeypatch.setattr(graph, "GRAPH", SimpleNamespace(invoke=invoke))
    state = graph.init_state(7, "Mathematics", "integers")
    state["queue"] = []
    state["mode"] = "learning"
    state["pending"] = _question()
    state["await_user"] = True

    result = graph.run_turn(
        state,
        answer=1,
        work="2 + 3 = 6\nEmail learner@example.com",
        confidence="high",
    )

    assert "learner@example.com" not in json.dumps(result)
    assert result["student_work"] is None
    assert result["diagnostic_history"][-1]["status"] == "slip"
