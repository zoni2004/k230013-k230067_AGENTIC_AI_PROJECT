"""Tools available to agents. Each agent has an allow-list (least privilege) and inputs are validated."""
import copy, json, random
from . import config, diagnostics
from .rag import Retriever

CUR = json.loads((config.DATA / "curriculum.json").read_text(encoding="utf-8"))
_R = None


def tx(v, lang):
    """Localise a string-or-{en,ur} value."""
    return v if isinstance(v, str) else (v.get(lang) or v["en"])


def _check_topic(topic):
    if topic is not None and topic not in CUR["topics"]:
        raise ValueError(f"unknown topic: {topic}")


def retrieve_lesson(
    query: str,
    topic=None,
    subject=None,
    k: int = 2,
    grade=None,
    language=None,
    source_titles=None,
):
    """source_titles: textbook chapters that may be cited (default: every active one).

    Hidden manifest rows are never returned; lesson notes always are.
    """
    global _R
    _check_topic(topic)
    if source_titles is None:
        from . import catalog
        source_titles = [row["title"] for row in catalog.sources()]
    _R = _R or Retriever()
    return _R.search(
        str(query)[:300],
        topic=topic,
        subject=subject,
        k=max(1, min(int(k), 4)),
        grade=grade,
        language=language,
        source_titles=list(source_titles),
    )


def _fresh(q):
    q = copy.deepcopy(q)
    random.shuffle(q["options"])
    return q


def by_id(qid):
    return _fresh(next(q for q in CUR["questions"] if q["id"] == qid))


def get_question(topic, exclude=()):
    _check_topic(topic)
    pool = [q for q in CUR["questions"] if q["topic"] == topic and not q.get("holdout")]
    return _fresh(random.choice([q for q in pool if q["id"] not in exclude] or pool))


def diagnostic_queue(topic, per_topic=2):
    """Prerequisite questions first, then the target topic."""
    _check_topic(topic)
    pre = CUR["topics"][topic].get("prereq")
    ids = []
    for t in ([pre] if pre else []) + [topic]:
        pool = [q["id"] for q in CUR["questions"] if q["topic"] == t and not q.get("holdout")]
        ids += random.sample(pool, min(per_topic, len(pool)))
    return ids


def score_answer(q, idx):
    o = q["options"][int(idx)]
    return {"correct": bool(o["ok"]), "misconception": None if o["ok"] else o.get("m")}


def analyze_response(q, idx, work="", confidence=None, history=(), session_id="default"):
    return diagnostics.analyze_response(
        q,
        idx,
        work=work,
        confidence=confidence,
        history=history,
        session_id=session_id,
    )


def find_prerequisite_gaps(target_topic, mastery, threshold, prior):
    _check_topic(target_topic)
    return diagnostics.find_prerequisite_gaps(
        CUR["topics"], target_topic, mastery, threshold, prior
    )


def update_mastery(p, correct, slip=0.10, guess=0.25, learn=0.15):
    """One Bayesian Knowledge Tracing step (a 2-state hidden Markov model / probabilistic graphical model)."""
    if correct:
        post = p * (1 - slip) / (p * (1 - slip) + (1 - p) * guess)
    else:
        post = p * slip / (p * slip + (1 - p) * (1 - guess))
    return round(post + (1 - post) * learn, 3)


def render_question(q, lang):
    return {"id": q["id"], "topic": q["topic"], "text": tx(q["q"], lang),
            "options": [tx(o["t"], lang) for o in q["options"]], "generated": bool(q.get("generated"))}


ALLOWED = {
    "planner": {"find_prerequisite_gaps"},
    "teacher": {"retrieve_lesson"},
    "assessor": {"retrieve_lesson", "get_question", "by_id"},
    "diagnostician": {"analyze_response"},
    "evaluator": {"score_answer", "update_mastery"},
}


def call(agent, tool, **kw):
    if tool not in ALLOWED.get(agent, set()):
        raise PermissionError(f"agent '{agent}' may not use tool '{tool}'")
    return globals()[tool](**kw)
