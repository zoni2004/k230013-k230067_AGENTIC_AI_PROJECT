"""Study help for a plan step: preparation tips, textbook reading and outside links.

Shared by the "My plans" page and the plan PDF. Links come from data/resources.json
(Wikipedia articles checked by hand) plus search links that do not go stale.
"""
from __future__ import annotations

import json
from functools import lru_cache
from urllib.parse import quote, quote_plus

from . import catalog, config
from .tools import CUR, tx

TEXT = {
    "en": {
        "wiki": "Wikipedia article (English)", "khan": "Khan Academy lessons and practice",
        "bbc": "BBC Bitesize revision guides", "video": "Video explanations (YouTube search)",
        "review": "First review {name}: you are at {value}, the target is {target}.",
        "read": "Read your textbook chapter: {title} ({pages} pages).",
        "read_plain": "Read your textbook chapter: {title}.",
        "note": "Read the TaleemAI lesson note for this topic (open it on the My plans page).",
        "note_below": "Read the TaleemAI lesson notes for this step (open them below).",
        "bring": "Have ready: {bring}",
        "target": "Aim for {target} mastery; the tutor moves you on when you reach it.",
    },
    "ur": {
        "wiki": "ویکیپیڈیا مضمون (انگریزی)", "khan": "خان اکیڈمی کے اسباق اور مشق",
        "bbc": "بی بی سی بائٹ سائز دہرائی", "video": "ویڈیو وضاحتیں (یوٹیوب تلاش، اردو)",
        "review": "پہلے {name} دہرائیں: آپ {value} پر ہیں، ہدف {target} ہے۔",
        "read": "اپنی نصابی کتاب کا باب پڑھیں: {title} ({pages} صفحات)۔",
        "read_plain": "اپنی نصابی کتاب کا باب پڑھیں: {title}۔",
        "note": "اس موضوع کا TaleemAI سبق پڑھیں (یہ 'میرے منصوبے' صفحے پر ہے)۔",
        "note_below": "اس قدم کے TaleemAI اسباق پڑھیں (نیچے کھولیں)۔",
        "bring": "تیار رکھیں: {bring}",
        "target": "{target} عبور کا ہدف رکھیں؛ وہاں پہنچنے پر ٹیوٹر آپ کو آگے لے جائے گا۔",
    },
}


@lru_cache(maxsize=1)
def _data() -> dict:
    path = config.DATA / "resources.json"
    return json.loads(path.read_text(encoding="utf-8")).get("topics", {}) if path.exists() else {}


def topic_name(topic: str, lang: str) -> str:
    return tx(CUR["topics"][topic]["name"], lang)


def links(topic: str, lang: str = "en") -> list[dict[str, str]]:
    """Outside resources for a topic: [{"label", "url"}]."""
    entry = _data().get(topic, {})
    search = entry.get("search") or CUR["topics"][topic]["name"]["en"]
    L = TEXT[lang if lang in TEXT else "en"]
    found = []
    if entry.get("wiki"):
        found.append({"label": L["wiki"], "url": entry["wiki"], "kind": "wiki"})
    found += [
        {"label": L["khan"], "kind": "khan",
         "url": f"https://www.khanacademy.org/search?page_search_query={quote(search)}"},
        {"label": L["bbc"], "kind": "bbc",
         "url": f"https://www.bbc.co.uk/bitesize/search?q={quote_plus(search)}"},
        {"label": L["video"], "kind": "video",
         "url": "https://www.youtube.com/results?search_query="
                + quote_plus(search + (" in urdu" if lang == "ur" else " explained"))},
    ]
    return found


def reading(topic: str, grade: int | None) -> list[dict]:
    """Textbook chapters for this topic at the learner's grade, with page ranges if known."""
    rows = []
    for row in catalog.textbook(topic, grade):
        pages = _page_count(row["file"])
        rows.append({**row, "pages": pages})
    return rows


@lru_cache(maxsize=64)
def _page_count(file: str) -> int | None:
    try:
        import pymupdf

        with pymupdf.open(config.DATA / file) as document:
            return document.page_count
    except Exception:
        return None


def notes(topic: str, lang: str = "en") -> list[str]:
    """The topic's curated lesson notes in the learner's language."""
    field = "text_ur" if lang == "ur" else "text_en"
    return [lesson.get(field) or lesson.get("text_en", "") for lesson in CUR["lessons"]
            if lesson["topic"] == topic and (lesson.get(field) or lesson.get("text_en"))]


def prepare(topic: str, lang: str, mastery: dict | None = None, grade: int | None = None,
            notes_below: bool = False) -> list[str]:
    """Ordered preparation steps for one plan step."""
    lang = lang if lang in TEXT else "en"
    L, mastery = TEXT[lang], mastery or {}
    target = f"{config.MASTERY_THRESHOLD:.0%}"
    steps = []
    prereq = CUR["topics"][topic].get("prereq")
    if prereq:
        value = float(mastery.get(prereq, config.PRIOR_MASTERY))
        if value < config.MASTERY_THRESHOLD:
            steps.append(L["review"].format(name=topic_name(prereq, lang), value=f"{value:.0%}", target=target))
    for row in reading(topic, grade):
        steps.append(
            L["read"].format(title=row["title"], pages=row["pages"]) if row["pages"]
            else L["read_plain"].format(title=row["title"])
        )
    if notes(topic, lang):
        steps.append(L["note_below" if notes_below else "note"])
    entry = _data().get(topic, {})
    steps += list((entry.get("prepare") or {}).get(lang) or (entry.get("prepare") or {}).get("en") or [])
    bring = (entry.get("bring") or {}).get(lang) or (entry.get("bring") or {}).get("en")
    if bring:
        steps.append(L["bring"].format(bring=bring))
    steps.append(L["target"].format(target=target))
    return steps


def plan_steps(state: dict) -> list[str]:
    """Topics to show for a plan: the remaining plan, or the lesson topic before/after it."""
    plan = [topic for topic in (state.get("plan") or []) if topic in CUR["topics"]]
    if plan:
        return plan
    topic = state.get("topic")
    return [topic] if topic in CUR["topics"] else []
