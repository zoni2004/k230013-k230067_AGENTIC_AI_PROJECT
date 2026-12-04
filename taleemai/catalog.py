"""What a learner can choose: grade, subject and topic combinations backed by ingested textbooks.

Built from the source manifest (data/sources.csv). A row counts when its status is
"active" (blank also counts) and its PDF is present under data/. Rows marked "hidden"
stay in the index but are neither offered nor cited. If no textbook is available at all
(for example a fresh checkout without the PDFs), every curriculum topic is offered at
its curriculum grade, taught from the stored notes only.
"""
from __future__ import annotations

import csv
from functools import lru_cache

from . import config
from .tools import CUR

MANIFEST = config.DATA / "sources.csv"
# Textbook subjects that the curriculum groups under "Science".
SUBJECT_ALIASES = {"physics": "Science", "chemistry": "Science", "biology": "Science",
                   "general science": "Science", "science": "Science",
                   "mathematics": "Mathematics", "maths": "Mathematics", "math": "Mathematics"}


def _subject(value: str) -> str:
    return SUBJECT_ALIASES.get(str(value).strip().lower(), str(value).strip())


@lru_cache(maxsize=1)
def sources() -> tuple[dict, ...]:
    """Active manifest rows whose PDF exists and whose topic is in the curriculum."""
    if not MANIFEST.exists():
        return ()
    rows = []
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            status = (row.get("status") or "active").strip().lower()
            topic = (row.get("topic") or "").strip()
            if status != "active" or topic not in CUR["topics"]:
                continue
            if not (config.DATA / row["file"]).exists():
                continue
            try:
                grade = int(row["grade"])
            except (TypeError, ValueError):
                continue
            rows.append({
                "title": row["title"].strip(), "grade": grade,
                "subject": _subject(row["subject"]), "topic": topic, "file": row["file"],
            })
    return tuple(rows)


@lru_cache(maxsize=1)
def offerings() -> tuple[tuple[int, str, str], ...]:
    """Sorted (grade, subject, topic) combinations a learner can pick."""
    found = {(row["grade"], CUR["topics"][row["topic"]]["subject"], row["topic"]) for row in sources()}
    if not found:  # notes-only demo: offer each topic at its curriculum grade
        found = {(t["grade"], t["subject"], key) for key, t in CUR["topics"].items()}
    return tuple(sorted(found))


def notes_only() -> bool:
    return not sources()


def grades() -> list[int]:
    return sorted({grade for grade, _, _ in offerings()})


def subjects(grade: int) -> list[str]:
    return sorted({subject for g, subject, _ in offerings() if g == grade})


def topics(grade: int, subject: str) -> list[str]:
    return [topic for g, s, topic in offerings() if g == grade and s == subject]


def offered(topic: str) -> bool:
    return any(t == topic for _, _, t in offerings())


def best_grade(topic: str, preferred: int | None = None) -> int | None:
    """Grade at which to teach a topic: the preferred one if offered, else the nearest lower, else any."""
    available = sorted({g for g, _, t in offerings() if t == topic})
    if not available:
        return None
    if preferred is None:
        return available[0]
    lower = [g for g in available if g <= preferred]
    return lower[-1] if lower else available[0]


def titles_for(topic: str, grade: int | None) -> list[str]:
    """Textbook chapters a lesson on this topic may cite at this grade.

    Exactly the learner's grade when available; otherwise the highest grade below it
    (e.g. a prerequisite only covered in an earlier book). Empty means notes only.
    """
    rows = [row for row in sources() if row["topic"] == topic]
    if grade is not None:
        exact = [row for row in rows if row["grade"] == int(grade)]
        if exact:
            return [row["title"] for row in exact]
        lower = [row for row in rows if row["grade"] < int(grade)]
        if lower:
            top = max(row["grade"] for row in lower)
            return [row["title"] for row in lower if row["grade"] == top]
        return []
    return [row["title"] for row in rows]


def titles_upto(subject: str | None, grade: int | None) -> list[str]:
    """Chapters at or below the learner's grade (for free-form questions)."""
    return [
        row["title"] for row in sources()
        if (subject is None or CUR["topics"][row["topic"]]["subject"] == subject)
        and (grade is None or row["grade"] <= int(grade))
    ]


def textbook(topic: str, grade: int | None) -> list[dict]:
    """Manifest rows for the chapters titles_for() selects (for plans and reading lists)."""
    wanted = set(titles_for(topic, grade))
    return [row for row in sources() if row["title"] in wanted]
