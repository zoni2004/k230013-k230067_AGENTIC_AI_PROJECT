"""Export a learner's current learning plan as a PDF (English or Urdu).

Uses PyMuPDF (already required for ingestion); its HTML layout shapes Urdu text
and lays it out right-to-left.
"""
from __future__ import annotations

import html
from datetime import date
from typing import Any

from . import config, diagnostics, resources
from .tools import CUR

LABELS = {
    "en": {
        "title": "My learning plan", "student": "Student", "grade": "Grade",
        "subject": "Subject", "topic": "Topic", "goal": "My goal", "date": "Date",
        "plan": "Plan", "step": "#", "now": "Now", "target": "Target", "status": "Status",
        "progress": "Progress on all topics", "prereq": "Prerequisites to review first",
        "revisit": "Ideas to revisit", "routine": "How to work through this plan",
        "guide": "How to prepare, step by step", "prepare": "Prepare", "links": "Helpful links",
        "empty_plan": "No steps left: you already meet the target for this topic.",
        "mastered": "Mastered", "getting": "Getting there", "practice": "Needs practice",
        "routine_steps": [
            "Read the lesson note for the first step, then try 3 practice questions.",
            "If an answer is wrong, read the hint before trying again.",
            "Move to the next step when the tutor shows you have reached {target}.",
            "Finish with the post-test, and ask your teacher about anything still unclear.",
        ],
        "footer": "Made with TaleemAI, a study helper. It does not replace your teacher.",
    },
    "ur": {
        "title": "میرا تعلیمی منصوبہ", "student": "طالب علم", "grade": "جماعت",
        "subject": "مضمون", "topic": "موضوع", "goal": "میرا ہدف", "date": "تاریخ",
        "plan": "منصوبہ", "step": "#", "now": "ابھی", "target": "ہدف", "status": "کیفیت",
        "progress": "تمام موضوعات میں پیش رفت", "prereq": "پہلے دہرانے والے موضوعات",
        "revisit": "دوبارہ دیکھنے والے تصورات", "routine": "اس منصوبے پر کیسے عمل کریں",
        "guide": "تیاری کیسے کریں، قدم بہ قدم", "prepare": "تیاری", "links": "مددگار روابط",
        "empty_plan": "کوئی قدم باقی نہیں: آپ اس موضوع کا ہدف پہلے ہی حاصل کر چکے ہیں۔",
        "mastered": "عبور حاصل", "getting": "بہتری جاری", "practice": "مشق درکار",
        "routine_steps": [
            "پہلے قدم کا سبق پڑھیں، پھر مشق کے 3 سوال حل کریں۔",
            "اگر جواب غلط ہو تو دوبارہ کوشش سے پہلے اشارہ پڑھیں۔",
            "جب ٹیوٹر دکھائے کہ آپ {target} تک پہنچ گئے ہیں تو اگلے قدم پر جائیں۔",
            "آخر میں پوسٹ ٹیسٹ دیں، اور جو بات واضح نہ ہو وہ اپنے استاد سے پوچھیں۔",
        ],
        "footer": "یہ TaleemAI سے بنایا گیا ہے، جو پڑھائی میں مددگار ہے اور استاد کا متبادل نہیں۔",
    },
}

SUBJECTS = {"Mathematics": {"en": "Mathematics", "ur": "ریاضی"},
            "Science": {"en": "Science", "ur": "سائنس"}}

CSS = """
* { font-family: sans-serif; }
body { color: #14302B; font-size: 10.5pt; line-height: 1.45; }
h1 { color: #0F7B5F; font-size: 20pt; margin: 0 0 2pt 0; }
h2 { color: #0F7B5F; font-size: 12.5pt; margin: 14pt 0 5pt 0; }
.sub { color: #5B6F6A; font-size: 9.5pt; margin-bottom: 8pt; }
table { width: 100%; border-collapse: collapse; }
th { background-color: #E4F3EE; color: #0F7B5F; text-align: left; padding: 5pt; font-size: 9.5pt; }
td { padding: 5pt; border-bottom: 1px solid #DCE7E3; }
.line { margin: 0 0 2pt 0; }
.k { color: #5B6F6A; font-weight: bold; }
.item { margin: 0 0 3pt 0; }
.mastered { color: #0F7B5F; font-weight: bold; }
.getting { color: #8A6210; font-weight: bold; }
.practice { color: #9D3D34; font-weight: bold; }
h3 { color: #14302B; font-size: 11pt; margin: 10pt 0 3pt 0; }
.label { color: #5B6F6A; font-weight: bold; font-size: 9.5pt; margin: 4pt 0 2pt 0; }
a { color: #0F7B5F; }
.url { color: #5B6F6A; font-size: 8pt; }
.footer { color: #5B6F6A; font-size: 8.5pt; margin-top: 18pt; border-top: 1px solid #DCE7E3; padding-top: 6pt; }
"""


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _topic(topic: str, lang: str) -> str:
    names = CUR["topics"].get(topic, {}).get("name", topic)
    return names.get(lang) or names.get("en", topic) if isinstance(names, dict) else str(names)


def _status(value: float, lang: str) -> tuple[str, str]:
    if value >= config.MASTERY_THRESHOLD:
        key = "mastered"
    elif value >= 0.5:
        key = "getting"
    else:
        key = "practice"
    return LABELS[lang][key], key


def _misconception(tag: str) -> str:
    text = str(tag).replace("_", " ")
    category = diagnostics.TAG_TO_CATEGORY.get(tag)
    if category and category in diagnostics.CATEGORY_LABELS:
        return f"{text} · {diagnostics.CATEGORY_LABELS[category]}"
    return text


def _ltr(value: Any, lang: str) -> str:
    """Escape; in Urdu, isolate non-Urdu text (English, dates) so it keeps its order."""
    text = _esc(value)
    if lang == "ur" and text and not any("؀" <= ch <= "ۿ" for ch in text):
        return f"‎{text}‎"  # left-to-right marks keep e.g. dates in order
    return text


def plan_html(state: dict[str, Any], username: str | None = None, lang: str | None = None,
              today: str | None = None) -> str:
    """Build the plan document as HTML (also handy for previews and tests)."""
    lang = lang if lang in LABELS else state.get("language", "en")
    lang = lang if lang in LABELS else "en"
    L = LABELS[lang]
    mastery = state.get("mastery", {})
    prior = config.PRIOR_MASTERY
    target = f"{config.MASTERY_THRESHOLD:.0%}"

    info = [
        (L["student"], username),
        (L["grade"], state.get("grade")),
        (L["subject"], SUBJECTS.get(state.get("subject"), {}).get(lang, state.get("subject"))),
        (L["topic"], _topic(state.get("topic", ""), lang)),
        (L["goal"], state.get("goal")),
        (L["date"], today or date.today().isoformat()),
    ]
    info_rows = "".join(
        f'<p class="line"><span class="k">{_esc(k)}:</span> {_ltr(v, lang)}</p>' for k, v in info if v
    )
    rtl = lang == "ur"

    def row(cells, tag="td"):
        cells = list(reversed(cells)) if rtl else cells  # tables are not mirrored
        return "<tr>" + "".join(
            f"<{tag}{attrs}>{body}</{tag}>" for body, attrs in cells
        ) + "</tr>"

    def items(lines, numbered=False):
        marks = list("۱۲۳۴۵۶۷۸۹") + ["۱۰", "۱۱", "۱۲"] if rtl else [str(i) for i in range(1, 13)]
        return "".join(
            f'<p class="item">{(marks[i] + (". " if not rtl else "۔ ")) if numbered else "• "}{line}</p>'
            for i, line in enumerate(lines)
        )

    plan = state.get("plan") or []
    if plan:
        rows = []
        for index, topic in enumerate(plan, start=1):
            value = float(mastery.get(topic, prior))
            label, cls = _status(value, lang)
            rows.append(row([
                (str(index), ""), (_esc(_topic(topic, lang)), ""), (f"{value:.0%}", ""),
                (target, ""), (_esc(label), f' class="{cls}"'),
            ]))
        plan_block = "<table>" + row(
            [(L[k], "") for k in ("step", "topic", "now", "target", "status")], "th"
        ) + "".join(rows) + "</table>"
    else:
        plan_block = f"<p>{_esc(L['empty_plan'])}</p>"

    progress = "".join(
        row([
            (_esc(_topic(topic, lang)), ""), (f"{float(value):.0%}", ""),
            (_esc(_status(float(value), lang)[0]), f' class="{_status(float(value), lang)[1]}"'),
        ])
        for topic, value in sorted(mastery.items()) if topic in CUR["topics"]
    )
    sections = [
        f"<h1>{_esc(L['title'])}</h1>",
        '<div class="sub">TaleemAI</div>',
        info_rows,
        f"<h2>{_esc(L['plan'])}</h2>{plan_block}",
    ]
    gaps = [gap.get("topic") for gap in state.get("prerequisite_gaps") or [] if gap.get("topic")]
    if gaps:
        sections.append(f"<h2>{_esc(L['prereq'])}</h2>" + items(_esc(_topic(g, lang)) for g in gaps))
    if progress:
        sections.append(
            f"<h2>{_esc(L['progress'])}</h2><table>"
            + row([(L["topic"], ""), (L["now"], ""), (L["status"], "")], "th")
            + progress + "</table>"
        )
    misconceptions = [
        m for m in state.get("misconceptions") or []
        if isinstance(m, dict) and m.get("tag")
    ]
    if misconceptions:
        seen, lines = set(), []
        for m in misconceptions:
            key = (m.get("topic"), m["tag"])
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"{_esc(_topic(m.get('topic', ''), lang))}: {_ltr(_misconception(m['tag']), lang)}")
        sections.append(f"<h2>{_esc(L['revisit'])}</h2>" + items(lines))
    guide = []
    mastery_now = state.get("mastery", {})
    for index, topic in enumerate(resources.plan_steps(state), start=1):
        steps = resources.prepare(topic, lang, mastery_now, state.get("grade"))
        link_items = [
            f'<a href="{_esc(link["url"])}">{_esc(link["label"])}</a>'
            f'<br><span class="url">{_ltr(link["url"], lang)}</span>'
            for link in resources.links(topic, lang)
        ]
        guide.append(
            f"<h3>{index}. {_esc(_topic(topic, lang))}</h3>"
            f'<p class="label">{_esc(L["prepare"])}</p>'
            + items((_esc(step_text) for step_text in steps), numbered=True)
            + f'<p class="label">{_esc(L["links"])}</p>' + items(link_items)
        )
    if guide:
        sections.append(f"<h2>{_esc(L['guide'])}</h2>" + "".join(guide))
    sections.append(
        f"<h2>{_esc(L['routine'])}</h2>"
        + items((_esc(s.format(target=target)) for s in L["routine_steps"]), numbered=True)
    )
    sections.append(f'<div class="footer">{_esc(L["footer"])}</div>')
    body = "".join(sections)
    if lang == "ur":
        # PyMuPDF applies RTL layout only per block (dir on a wrapper is ignored), and
        # treats text-align: right as "end", so set dir="rtl" on each block instead.
        right = ' dir="rtl"'
        for tag in ("<h1", "<h2", "<h3", "<p", "<div"):
            body = body.replace(tag, tag + right)
        return f'<body><div class="rtl">{body}</div></body>'
    return f"<body><div>{body}</div></body>"


def build_plan_pdf(state: dict[str, Any], username: str | None = None,
                   lang: str | None = None, today: str | None = None) -> bytes:
    """Return the learning plan as PDF bytes (A4, flows onto more pages if needed)."""
    import pymupdf

    story = pymupdf.Story(html=plan_html(state, username, lang, today), user_css=CSS)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (48, 48, -48, -48)

    def rectfn(rect_num, filled):
        return mediabox, where, None

    document = story.write_with_links(rectfn)  # keeps <a href> links clickable
    try:
        return document.tobytes(garbage=3, deflate=True)
    finally:
        document.close()
