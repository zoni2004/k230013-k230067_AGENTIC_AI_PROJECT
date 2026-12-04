"""Teacher review of curriculum content (notes, questions, Urdu translations).

``export_rows`` flattens curriculum.json into one row per reviewable text;
``apply_review`` writes a teacher's verdicts and corrections back. Each row keeps
the original English/Urdu text so edits made to curriculum.json after export are
detected as conflicts instead of being silently overwritten.
"""
from __future__ import annotations

import copy
from datetime import date
from typing import Any

REVIEW_COLUMNS = [
    "content_ok", "urdu_ok", "corrected_english", "corrected_urdu", "comments", "reviewer",
]
INFO_COLUMNS = [
    "row_id", "item_type", "topic", "grade", "subject", "part", "answer_key", "english", "urdu",
]
COLUMNS = INFO_COLUMNS + REVIEW_COLUMNS
NOT_APPLICABLE = "(same in both languages)"
YES = {"yes", "y", "ok", "correct", "true", "1", "ہاں", "جی"}
NO = {"no", "n", "wrong", "incorrect", "false", "0", "نہیں"}


def _pair(value: Any) -> tuple[str, str | None]:
    """Return (english, urdu); urdu is None for language-neutral strings."""
    if isinstance(value, dict):
        return str(value.get("en") or ""), str(value.get("ur") or "")
    return str(value), None


def export_rows(curriculum: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    topics = curriculum["topics"]

    def add(row_id, item_type, topic, part, value, answer_key=""):
        english, urdu = _pair(value)
        info = topics.get(topic, {})
        rows.append({
            "row_id": row_id, "item_type": item_type, "topic": topic,
            "grade": info.get("grade", ""), "subject": info.get("subject", ""),
            "part": part, "answer_key": answer_key, "english": english,
            "urdu": NOT_APPLICABLE if urdu is None else urdu,
            **{column: "" for column in REVIEW_COLUMNS},
        })

    for topic_id, topic in topics.items():
        add(f"topic:{topic_id}:name", "topic", topic_id, "topic name", topic["name"])
    for lesson in curriculum["lessons"]:
        add(
            f"lesson:{lesson['id']}:text", "lesson", lesson["topic"], "lesson note",
            {"en": lesson.get("text_en", ""), "ur": lesson.get("text_ur", "")},
        )
    for question in curriculum["questions"]:
        qid, topic = question["id"], question["topic"]
        add(f"question:{qid}:q", "question", topic, "question", question["q"])
        for index, option in enumerate(question["options"]):
            key = "CORRECT ANSWER" if option["ok"] else (
                f"wrong (misconception: {option['m']})" if option.get("m") else "wrong"
            )
            add(f"question:{qid}:option:{index}", "question", topic,
                f"option {chr(65 + index)}", option["t"], key)
        if "hint" in question:
            add(f"question:{qid}:hint", "question", topic, "hint", question["hint"])
        add(f"question:{qid}:explain", "question", topic, "explanation", question["explain"])
    return rows


def _verdict(value: Any) -> str | None:
    text = str(value or "").strip().casefold()
    if not text:
        return None
    if text in YES:
        return "yes"
    if text in NO:
        return "no"
    raise ValueError(f"verdict must be yes or no, got {value!r}")


def _locate(curriculum, row_id):
    """Return (getter, setter, item_key) for a row_id."""
    parts = row_id.split(":")
    kind = parts[0]
    if kind == "topic" and len(parts) == 3 and parts[2] == "name":
        topic = curriculum["topics"][parts[1]]
        return (lambda: topic["name"],
                lambda v: topic.__setitem__("name", v), ("topic", parts[1]))
    if kind == "lesson" and len(parts) == 3:
        lesson = next(l for l in curriculum["lessons"] if l["id"] == parts[1])

        def set_lesson(value):
            lesson["text_en"], lesson["text_ur"] = value["en"], value["ur"]
        return (lambda: {"en": lesson.get("text_en", ""), "ur": lesson.get("text_ur", "")},
                set_lesson, ("lesson", parts[1]))
    if kind == "question":
        question = next(q for q in curriculum["questions"] if q["id"] == parts[1])
        if parts[2] == "option" and len(parts) == 4:
            option = question["options"][int(parts[3])]
            return (lambda: option["t"], lambda v: option.__setitem__("t", v),
                    ("question", parts[1]))
        if parts[2] in {"q", "hint", "explain"} and len(parts) == 3:
            field = parts[2]
            return (lambda: question[field], lambda v: question.__setitem__(field, v),
                    ("question", parts[1]))
    raise KeyError(row_id)


def apply_review(curriculum: dict[str, Any], sheet_rows: list[dict[str, Any]],
                 reviewed_on: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply teacher verdicts/corrections. Returns (new_curriculum, report)."""
    result = copy.deepcopy(curriculum)
    reviewed_on = reviewed_on or date.today().isoformat()
    report = {"corrected": [], "rejected": [], "conflicts": [], "unknown": [],
              "errors": [], "items": {}}
    item_rows: dict[tuple, list[str]] = {}
    item_reviewers: dict[tuple, set] = {}

    for row in sheet_rows:
        row_id = str(row.get("row_id") or "").strip()
        if not row_id:
            continue
        try:
            get, set_, item = _locate(result, row_id)
        except (KeyError, StopIteration, IndexError, ValueError):
            report["unknown"].append(row_id)
            continue
        try:
            content_ok = _verdict(row.get("content_ok"))
            urdu_ok = _verdict(row.get("urdu_ok"))
        except ValueError as exc:
            report["errors"].append(f"{row_id}: {exc}")
            continue
        new_en = str(row.get("corrected_english") or "").strip()
        new_ur = str(row.get("corrected_urdu") or "").strip()
        english, urdu = _pair(get())
        sheet_urdu = str(row.get("urdu") or "")
        if (str(row.get("english") or "") != english
                or (urdu is not None and sheet_urdu != urdu)):
            report["conflicts"].append(row_id)
            continue

        if new_en or new_ur:
            final_en = new_en or english
            if urdu is None and not new_ur:
                set_(final_en)
            else:
                set_({"en": final_en, "ur": new_ur or urdu or final_en})
            report["corrected"].append(row_id)

        urdu_needed = urdu is not None or bool(new_ur)
        if content_ok is None and urdu_ok is None and not (new_en or new_ur):
            state = "unreviewed"
        elif ((content_ok == "yes" or new_en)
              and (not urdu_needed or urdu_ok == "yes" or new_ur or urdu is None)):
            state = "approved"
        else:
            state = "rejected"
            report["rejected"].append(row_id)
        item_rows.setdefault(item, []).append(state)
        reviewer = str(row.get("reviewer") or "").strip()
        if reviewer and state != "unreviewed":
            item_reviewers.setdefault(item, set()).add(reviewer)

    for item, states in item_rows.items():
        kind, item_id = item
        if kind == "topic":
            continue
        if "rejected" in states:
            status = "needs_revision"
        elif all(state == "approved" for state in states):
            status = "teacher_reviewed"
        else:
            continue
        collection = result["lessons"] if kind == "lesson" else result["questions"]
        target = next(x for x in collection if x["id"] == item_id)
        target["review_status"] = status
        target["reviewed_on"] = reviewed_on
        if item_reviewers.get(item):
            target["reviewed_by"] = ", ".join(sorted(item_reviewers[item]))
        report["items"][f"{kind}:{item_id}"] = status

    report["errors"].extend(validate(result))
    return result, report


def validate(curriculum: dict[str, Any]) -> list[str]:
    errors = []
    for question in curriculum["questions"]:
        if sum(bool(o["ok"]) for o in question["options"]) != 1:
            errors.append(f"{question['id']}: must have exactly one correct option")
        for lang in ("en", "ur"):
            texts = [
                (o["t"].get(lang) if isinstance(o["t"], dict) else o["t"]) or ""
                for o in question["options"]
            ]
            if any(not t.strip() for t in texts):
                errors.append(f"{question['id']}: empty option text ({lang})")
            if len({t.strip().casefold() for t in texts}) != len(texts):
                errors.append(f"{question['id']}: duplicate option text ({lang})")
    for lesson in curriculum["lessons"]:
        if not lesson.get("text_en", "").strip() or not lesson.get("text_ur", "").strip():
            errors.append(f"{lesson['id']}: lesson text missing in a language")
    return errors
