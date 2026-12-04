"""LangGraph workflow: supervisor-orchestrated, stateful, with conditional routing."""
from typing import TypedDict
import uuid
from langgraph.graph import StateGraph, START, END
from . import agents, guardrails, tools
from .messages import msg


class LearnerState(TypedDict, total=False):
    grade: int; subject: str; topic: str; language: str; session_id: str; goal: str
    mode: str; queue: list; plan: list; current: str
    needs_teaching: bool; teach_style: str
    wrong_streak: int; reteaches: int; remediated: list; escalated: bool
    mastery: dict; misconceptions: list; diagnostic_history: list; prerequisite_gaps: list; seen: list
    pending: dict; last_q: dict; diagnosis: dict; student_answer: int; student_question: str
    student_work: str; student_confidence: str
    out: list; log: list; await_user: bool; steps: int; next: str
    safety_events: list; safety_escalations: list; safety_hold: bool; academic_hold: bool


WORKERS = ["planner", "teacher", "assessor", "diagnostician", "evaluator"]


def _build():
    g = StateGraph(LearnerState)
    g.add_node("supervisor", agents.supervisor)
    for w in WORKERS:
        g.add_node(w, getattr(agents, w))
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"], {**{w: w for w in WORKERS}, "end": END})
    for w in WORKERS:  # a worker either hands control back to the supervisor or waits for the student
        g.add_conditional_edges(w, lambda s: "wait" if s.get("await_user") else "supervisor",
                                {"wait": END, "supervisor": "supervisor"})
    return g.compile()


GRAPH = _build()


GOAL_MAX_CHARS = 200


def init_state(grade, subject, topic, language="en", goal=None, profile=None):
    """Create a session state.

    goal: optional free-text learning goal (PII-redacted, safety-screened, max 200 chars).
    profile: optional persisted learner profile ({"mastery": {topic: p}}) from earlier
    sessions; its mastery estimates seed this session's BKT priors.
    """
    session_id = uuid.uuid4().hex
    seeded = {
        t: float(p) for t, p in ((profile or {}).get("mastery") or {}).items()
        if t in tools.CUR["topics"] and isinstance(p, (int, float)) and 0.0 <= p <= 1.0
    }
    state = _init(grade, subject, topic, language, session_id, seeded)
    if goal is not None and str(goal).strip():
        state = _apply_goal(state, str(goal).strip()[:GOAL_MAX_CHARS])
    return state


def _apply_goal(state, goal):
    assessment = guardrails.assess(
        goal, state["language"], use_classifier=False, session_id=state["session_id"],
    )
    event = guardrails.safety_event(assessment)
    if not event["categories"]:
        return {**state, "goal": assessment["redacted_text"]}
    state = {**state, "safety_events": [event]}
    if assessment["severity"] >= 2:
        state["safety_escalations"] = [{**event, "status": "open", "recipient": "teacher_guardian"}]
    if assessment["action"] == "stop":
        return {**state, "goal": None, "safety_hold": True, "escalated": True,
                "log": [msg("safety", "supervisor", "flow_stopped",
                            categories=event["categories"], severity=event["severity"])]}
    return {**state, "goal": assessment["redacted_text"]}


def _init(grade, subject, topic, language, session_id, mastery):
    return dict(grade=grade, subject=subject, topic=topic, language=language, goal=None,
                session_id=session_id, mode="diagnostic",
                queue=tools.diagnostic_queue(topic), plan=[], current=topic, needs_teaching=False,
                teach_style="explain", wrong_streak=0, reteaches=0, remediated=[], escalated=False,
                mastery=dict(mastery), misconceptions=[], diagnostic_history=[], prerequisite_gaps=[],
                seen=[], pending=None, last_q=None, diagnosis=None, student_answer=None,
                student_question=None, student_work=None, student_confidence=None,
                out=[], log=[], await_user=False, steps=0, next="",
                safety_events=[], safety_escalations=[], safety_hold=False, academic_hold=False)


def run_turn(state, answer=None, question=None, work=None, confidence=None):
    """One student interaction = one graph run (ends when it needs the student again)."""
    if confidence not in (None, "low", "medium", "high"):
        raise ValueError("confidence must be low, medium, high, or omitted")
    if confidence is not None and answer is None:
        raise ValueError("confidence can only accompany an answer")
    if work is not None and answer is None:
        raise ValueError("written work can only accompany an answer")
    if answer is not None and question is not None:
        raise ValueError("an answer and a separate question must be submitted separately")
    if work is not None and len(str(work)) > 2000:
        raise ValueError("written work exceeds the 2000-character limit")
    safe_work = guardrails.redact_pii(str(work)) if work is not None else None
    out, q = [], None
    lang = state["language"]
    if state.get("safety_hold"):
        return {
            **state,
            "student_answer": None,
            "student_question": None,
            "out": [{"agent": "safety", "text": guardrails.supportive_message(lang), "sources": []}],
            "await_user": True,
            "steps": 0,
        }
    learner_text = question if question else work
    if learner_text:
        assessment = guardrails.assess(
            learner_text,
            lang,
            use_classifier=question is not None,
            session_id=state.get("session_id", "default"),
        )
        event = guardrails.safety_event(assessment)
        q = assessment["redacted_text"] if question else None
        if event["categories"]:
            events = list(state.get("safety_events", [])) + [event]
            state = {**state, "safety_events": events}
            if assessment["action"] == "check_in":
                out.append({
                    "agent": "safety",
                    "text": guardrails.CHECK_IN[lang],
                    "sources": [],
                })
            if assessment["severity"] >= 2:
                escalation = {**event, "status": "open", "recipient": "teacher_guardian"}
                state = {
                    **state,
                    "safety_escalations": list(state.get("safety_escalations", [])) + [escalation],
                }
            if assessment["action"] == "stop":
                blocked = msg(
                    "safety", "supervisor", "flow_stopped",
                    categories=event["categories"], severity=event["severity"],
                )
                return {
                    **state,
                    "student_answer": None,
                    "student_question": None,
                    "out": [{
                        "agent": "safety",
                        "text": guardrails.supportive_message(lang),
                        "sources": [],
                    }],
                    "log": list(state["log"]) + [blocked],
                    "await_user": True,
                    "steps": 0,
                    "safety_hold": True,
                    "escalated": True,
                }
            state = {
                **state,
                "log": list(state["log"]) + [msg(
                    "safety", "supervisor", "assessment",
                    categories=event["categories"], severity=event["severity"],
                    action=event["action"],
                )],
            }
        if state.get("academic_hold"):
            if guardrails.has_attempt(q):
                state = {**state, "academic_hold": False}
            else:
                return {
                    **state,
                    "student_answer": None,
                    "student_question": None,
                    "out": [{
                        "agent": "teacher",
                        "text": guardrails.ATTEMPT_REQUIRED[lang],
                        "sources": [],
                    }],
                    "await_user": True,
                    "steps": 0,
                }
        elif guardrails.requires_attempt(q):
            state = {**state, "academic_hold": True}
    if state.get("academic_hold") and not question:
        return {
            **state,
            "student_answer": None,
            "student_question": None,
            "out": [{
                "agent": "teacher",
                "text": guardrails.ATTEMPT_REQUIRED[lang],
                "sources": [],
            }],
            "await_user": True,
            "steps": 0,
        }
    s = {
        **state,
        "student_answer": answer,
        "student_question": q,
        "student_work": safe_work if answer is not None else None,
        "student_confidence": confidence if answer is not None else None,
        "diagnosis": None,
        "out": out,
        "await_user": False,
        "steps": 0,
    }
    return GRAPH.invoke(s)


def view(s):
    """Public view for UI/API: the pending question WITHOUT the answer key."""
    p = tools.render_question(s["pending"], s["language"]) if s.get("pending") else None
    return {"mode": s["mode"], "plan": s["plan"], "current": s["current"], "mastery": s["mastery"],
            "pending": p, "out": s["out"], "escalated": s.get("escalated", False), "goal": s.get("goal"),
            "prerequisite_gaps": s.get("prerequisite_gaps", [])}
