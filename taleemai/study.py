"""Learner-evaluation instruments: pre/post topic tests and the System Usability Scale.

The pre/post test uses every bank question for the target topic and its direct
prerequisite, scored without feedback. Because the same bank also feeds
practice, a post-test gain partly reflects item familiarity; report this
limitation, or add held-out items (``"holdout": true`` in curriculum.json,
which are then used only for tests, never for practice).
"""
from statistics import mean, stdev

from .tools import CUR, _fresh

SUS_ITEMS = [
    {"en": "I think that I would like to use TaleemAI frequently.",
     "ur": "میرا خیال ہے کہ میں TaleemAI کو اکثر استعمال کرنا چاہوں گا/گی۔"},
    {"en": "I found TaleemAI unnecessarily complex.",
     "ur": "مجھے TaleemAI غیر ضروری طور پر پیچیدہ لگا۔"},
    {"en": "I thought TaleemAI was easy to use.",
     "ur": "میرے خیال میں TaleemAI استعمال کرنا آسان تھا۔"},
    {"en": "I think that I would need help from a technical person to use TaleemAI.",
     "ur": "مجھے TaleemAI استعمال کرنے کے لیے کسی تکنیکی ماہر کی مدد درکار ہوگی۔"},
    {"en": "I found the various functions in TaleemAI were well integrated.",
     "ur": "TaleemAI کے مختلف حصے آپس میں اچھی طرح جڑے ہوئے تھے۔"},
    {"en": "I thought there was too much inconsistency in TaleemAI.",
     "ur": "میرے خیال میں TaleemAI میں بہت زیادہ بے ربطی تھی۔"},
    {"en": "I would imagine that most students would learn to use TaleemAI very quickly.",
     "ur": "میرا خیال ہے کہ زیادہ تر طلبہ TaleemAI جلد استعمال کرنا سیکھ لیں گے۔"},
    {"en": "I found TaleemAI very cumbersome to use.",
     "ur": "مجھے TaleemAI استعمال کرنا بہت مشکل لگا۔"},
    {"en": "I felt very confident using TaleemAI.",
     "ur": "TaleemAI استعمال کرتے ہوئے مجھے بہت اعتماد محسوس ہوا۔"},
    {"en": "I needed to learn a lot of things before I could get going with TaleemAI.",
     "ur": "TaleemAI شروع کرنے سے پہلے مجھے بہت سی چیزیں سیکھنی پڑیں۔"},
]


def sus_score(answers):
    """Standard SUS scoring: 10 answers on a 1-5 scale -> 0-100."""
    answers = [int(a) for a in answers]
    if len(answers) != 10 or any(a < 1 or a > 5 for a in answers):
        raise ValueError("SUS needs ten answers between 1 and 5")
    total = sum((a - 1) if i % 2 == 0 else (5 - a) for i, a in enumerate(answers))
    return total * 2.5


def exam_topics(topic):
    if topic not in CUR["topics"]:
        raise ValueError(f"unknown topic: {topic}")
    pre = CUR["topics"][topic].get("prereq")
    return ([pre] if pre else []) + [topic]


def exam_questions(topic):
    """All bank questions for the topic and its prerequisite, options shuffled."""
    topics = set(exam_topics(topic))
    pool = [q for q in CUR["questions"] if q["topic"] in topics]
    holdout = [q for q in pool if q.get("holdout")]
    return [_fresh(q) for q in (holdout or pool)]


def score_exam(questions, choices):
    """choices: list of selected option indices (None = unanswered)."""
    if len(choices) != len(questions):
        raise ValueError("one choice per question is required")
    score = 0
    for question, choice in zip(questions, choices):
        if choice is not None and 0 <= int(choice) < len(question["options"]):
            score += bool(question["options"][int(choice)]["ok"])
    return score, len(questions)


def summarize(data):
    """Paired pre/post gains (first pre vs. last post per learner and topic) and SUS."""
    first_pre, last_post = {}, {}
    for row in data["assessments"]:
        key = (row["owner_id"], row["topic"])
        fraction = row["score"] / row["total"]
        if row["kind"] == "pre":
            first_pre.setdefault(key, fraction)
        else:
            last_post[key] = fraction
    pairs = [(first_pre[k], last_post[k]) for k in first_pre if k in last_post]
    gains = [post - pre for pre, post in pairs]
    normalized = [(post - pre) / (1 - pre) for pre, post in pairs if pre < 1]
    sus = [row["sus_score"] for row in data["usability"]]

    def describe(values):
        if not values:
            return None
        return {
            "n": len(values),
            "mean": round(mean(values), 3),
            "sd": round(stdev(values), 3) if len(values) > 1 else None,
        }

    return {
        "paired_tests": len(pairs),
        "pre": describe([p for p, _ in pairs]),
        "post": describe([q for _, q in pairs]),
        "gain": describe(gains),
        "normalized_gain": describe(normalized),
        "improved": sum(g > 0 for g in gains),
        "unchanged": sum(g == 0 for g in gains),
        "declined": sum(g < 0 for g in gains),
        "sus": describe(sus),
    }
