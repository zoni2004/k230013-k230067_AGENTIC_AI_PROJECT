"""TaleemAI Streamlit UI. Run: streamlit run app.py"""
import html
import re
import uuid

import streamlit as st

from taleemai import (auth, catalog, config, diagnostics, graph, llm, plan_pdf, resources,
                      store, study)
from taleemai.tools import CUR

st.set_page_config(
    page_title="TaleemAI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)
ss = st.session_state
ss.setdefault("dark", False)

# ====================================================================== theme
THEMES = {
    "light": {
        "ink": "#102A26", "muted": "#5E716C", "paper": "#F4F7F6", "surface": "#FFFFFF",
        "field": "#FFFFFF", "line": "#E1EAE7", "chip": "#EEF1F0", "track": "#E9EFED",
        "brand": "#0E7C66", "brand-2": "#16997C", "brand-deep": "#0A4D41", "brand-soft": "#E3F4EF",
        "brand-line": "#CBE9E0", "hover-line": "#A9D8CB",
        "amber": "#F2A93B", "amber-soft": "#FFF4E0", "amber-ink": "#8A5A0B", "amber-line": "#F3DDB2",
        "red": "#C2493D", "red-soft": "#FCEBE8", "red-ink": "#9D3D34",
        "blue": "#2F6FDB", "blue-soft": "#E8F0FD", "violet": "#6D4BD8", "violet-soft": "#EFEAFD",
        "finish": "linear-gradient(135deg, #FFF8EA 0%, #FFFFFF 70%)",
        "shadow": "0 1px 2px rgba(16,42,38,.04), 0 8px 24px rgba(16,42,38,.06)",
    },
    "dark": {
        "ink": "#E4EEEB", "muted": "#9BB0AA", "paper": "#0B1513", "surface": "#13201D",
        "field": "#0F1B18", "line": "#253530", "chip": "#1C2A27", "track": "#22322E",
        "brand": "#2DBA95", "brand-2": "#1E9C7C", "brand-deep": "#0A4D41", "brand-soft": "#163A31",
        "brand-line": "#25584A", "hover-line": "#2F6F5E",
        "amber": "#F2A93B", "amber-soft": "#33291A", "amber-ink": "#F4C77A", "amber-line": "#5A4520",
        "red": "#E0715F", "red-soft": "#3A1F1C", "red-ink": "#F0A397",
        "blue": "#86AEF2", "blue-soft": "#1B2943", "violet": "#B39CF4", "violet-soft": "#28213F",
        "finish": "linear-gradient(135deg, #2A2417 0%, #13201D 70%)",
        "shadow": "0 1px 2px rgba(0,0,0,.35), 0 8px 24px rgba(0,0,0,.30)",
    },
}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, button, input, textarea, select {
  font-family: "Plus Jakarta Sans", system-ui, sans-serif;
}
/* ---------- base + native widgets follow the theme ---------- */
.stApp { background: var(--paper); color: var(--ink); }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--ink); letter-spacing: -0.02em; }
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
.stRadio label, .stCheckbox label, .stToggle label, [data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p, [data-testid="stMetricValue"], [data-testid="stMetricLabel"] p,
button[role="tab"] p, [data-testid="stText"] { color: var(--ink); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
.stApp input, .stApp textarea, [data-baseweb="input"], [data-baseweb="base-input"],
[data-baseweb="textarea"], [data-baseweb="select"] > div {
  background-color: var(--field) !important; color: var(--ink) !important; border-color: var(--line) !important;
}
.stApp input::placeholder, .stApp textarea::placeholder { color: var(--muted) !important; opacity: .8; }
[data-baseweb="select"] svg { fill: var(--muted); }
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
  background: var(--surface) !important;
}
[data-baseweb="popover"] li { color: var(--ink) !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: var(--brand-soft) !important; }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"][style*="border"] { border-color: var(--line) !important; }
header[data-testid="stHeader"] { display: none; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none; }
#MainMenu, footer, .stDeployButton { visibility: hidden; }
.block-container { max-width: 1260px; padding-top: 0.8rem; padding-bottom: 4rem; }
.stApp a { color: var(--brand); }

/* ---------- top bar ---------- */
.st-key-topbar {
  position: sticky; top: 0; z-index: 90; background: color-mix(in srgb, var(--paper) 88%, transparent);
  backdrop-filter: blur(10px); border-bottom: 1px solid var(--line); padding: 8px 0 6px; margin-bottom: 14px;
}
.brand { display: flex; align-items: center; gap: 10px; }
.brand-mark {
  width: 38px; height: 38px; border-radius: 12px; display: grid; place-items: center; flex: none;
  background: linear-gradient(135deg, var(--brand) 0%, #19A585 100%); color: #fff;
  font-weight: 800; font-size: 1.1rem; box-shadow: 0 6px 16px rgba(14, 124, 102, .28);
}
.brand-name { font-weight: 800; font-size: 1.08rem; line-height: 1.1; color: var(--ink); }
.brand-tag { color: var(--muted); font-size: .72rem; white-space: nowrap; }
.st-key-nav [role="radiogroup"] { gap: 4px; flex-wrap: nowrap; }
.st-key-nav [data-testid="stRadioOption"] {
  border-radius: 999px; padding: 6px 12px; margin: 0; border: 1px solid transparent; transition: all .12s ease;
}
.st-key-nav [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none !important; }
.st-key-nav [data-testid="stRadioOption"]:hover { background: var(--chip); }
.st-key-nav [data-testid="stRadioOption"][data-selected="true"] { background: var(--brand-soft); border-color: var(--brand-line); }
.st-key-nav [data-testid="stRadioOption"] p { white-space: nowrap; font-weight: 600; }
.st-key-nav [data-testid="stRadioOption"][data-selected="true"] p { color: var(--brand); font-weight: 800; }
.stButton > button[kind^="primary"] p, .stFormSubmitButton > button[kind^="primary"] p,
.stDownloadButton > button[kind^="primary"] p { color: #fff !important; }
[data-baseweb="select"] > div > div, [data-baseweb="select"] > div > div > div,
[data-baseweb="input"] > div { background-color: transparent !important; }
[data-baseweb="input"], [data-baseweb="textarea"] { border: 1px solid var(--line) !important; }
[data-testid="stChatMessage"] > div[aria-hidden="true"], [data-testid^="stChatMessageAvatar"] {
  background: var(--chip) !important; border-color: var(--line) !important;
}
.st-key-nav [role="radiogroup"] > label:hover { background: var(--chip); }
.st-key-nav [role="radiogroup"] > label:has(input:checked) {
  background: var(--brand-soft); border-color: var(--brand-line);
}
.st-key-nav [role="radiogroup"] > label:has(input:checked) p { color: var(--brand); font-weight: 800; }
.user-chip { display: flex; align-items: center; gap: 8px; justify-content: flex-end; }
.avatar {
  width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center; flex: none;
  background: var(--brand-soft); color: var(--brand); font-weight: 800; font-size: .85rem;
}
.user-name { font-weight: 700; font-size: .85rem; color: var(--ink); line-height: 1.1; }
.pill {
  display: inline-flex; align-items: center; gap: 5px; border-radius: 999px;
  padding: 2px 8px; font-size: .66rem; font-weight: 700; white-space: nowrap;
}
.pill.on { background: var(--brand-soft); color: var(--brand); }
.pill.off { background: var(--chip); color: var(--muted); }

/* ---------- lesson setup bar ---------- */
.st-key-setup {
  background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
  padding: 12px 16px 6px; box-shadow: var(--shadow); margin-bottom: 18px;
}
.setup-h { font-weight: 800; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }

/* ---------- hero ---------- */
.hero {
  position: relative; overflow: hidden; border-radius: 22px; padding: 22px 26px 20px;
  margin-bottom: 18px; color: #fff;
  background:
    radial-gradient(circle at 92% 8%, rgba(255,255,255,.16) 0, rgba(255,255,255,0) 38%),
    radial-gradient(circle at 75% 120%, rgba(242,169,59,.35) 0, rgba(242,169,59,0) 45%),
    linear-gradient(135deg, var(--brand-deep) 0%, #0E7C66 60%, #18A383 100%);
  box-shadow: 0 14px 34px rgba(10, 77, 65, .22);
}
.stApp .hero h1 { color: #fff; margin: 6px 0 6px; font-size: 1.75rem; font-weight: 800; }
.hero p { margin: 0; color: rgba(255,255,255,.88) !important; font-size: .97rem; max-width: 760px; }
.hero .chips { display: flex; gap: 6px; flex-wrap: wrap; }
.hero .chip {
  background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.22);
  color: #fff; border-radius: 999px; padding: 3px 10px; font-size: .74rem; font-weight: 700;
}
.stepper { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
.step {
  display: inline-flex; align-items: center; gap: 8px; border-radius: 999px; padding: 6px 12px 6px 6px;
  font-size: .8rem; font-weight: 700; background: rgba(255,255,255,.10); color: rgba(255,255,255,.78);
  border: 1px solid rgba(255,255,255,.18);
}
.step .n { width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center;
  background: rgba(255,255,255,.18); font-size: .72rem; }
.step.active { background: #fff; color: #0A4D41; }
.step.active .n { background: #0E7C66; color: #fff; }
.step.done { color: #fff; }
.step.done .n { background: var(--amber); color: #0A4D41; }

/* ---------- cards ---------- */
.ta-card {
  background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
  padding: 16px 18px; box-shadow: var(--shadow); margin-bottom: 12px;
}
.ta-card-title { font-weight: 800; margin-bottom: 6px; font-size: .95rem; color: var(--ink); }
.ta-card-body { color: var(--muted); line-height: 1.6; font-size: .92rem; }
.ta-card.accent { border-left: 4px solid var(--amber); }
.feature .ico { font-size: 1.5rem; }
.section-h { font-weight: 800; font-size: 1.02rem; margin: 6px 0 10px; color: var(--ink); }
.section-sub { color: var(--muted); font-size: .85rem; margin: -6px 0 10px; }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
  padding: 12px 16px; margin-bottom: 10px; box-shadow: 0 1px 2px rgba(0,0,0,.04);
}
[data-testid="stChatMessage"]:has(.msg-label.you) {
  background: var(--brand-soft); border-color: var(--brand-line); margin-left: auto; max-width: 85%;
}
[data-testid="stChatMessage"]:has(.msg-label.safety) { background: var(--amber-soft); border-color: var(--amber-line); }
.msg-label {
  display: inline-block; font-size: .7rem; font-weight: 800; text-transform: uppercase;
  letter-spacing: .06em; border-radius: 6px; padding: 2px 7px; margin-bottom: 4px;
}
.msg-label.tutor { background: var(--blue-soft); color: var(--blue); }
.msg-label.feedback { background: var(--brand-soft); color: var(--brand); }
.msg-label.planner { background: var(--violet-soft); color: var(--violet); }
.msg-label.question { background: var(--chip); color: var(--muted); }
.msg-label.safety { background: var(--amber-soft); color: var(--amber-ink); }
.msg-label.you { background: var(--surface); color: var(--brand); }
.sources { color: var(--muted); font-size: .76rem; margin-top: 6px; }

/* ---------- forms & buttons ---------- */
[data-testid="stForm"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: 20px;
  padding: 18px 20px; box-shadow: var(--shadow);
}
.q-head { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }
.q-tag {
  background: var(--amber-soft); color: var(--amber-ink); border-radius: 999px; padding: 3px 10px;
  font-size: .72rem; font-weight: 800; text-transform: uppercase; letter-spacing: .06em;
}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button, .stLinkButton > a {
  border-radius: 12px; min-height: 42px; font-weight: 700; transition: all .15s ease;
}
.stButton > button[kind^="secondary"], .stFormSubmitButton > button[kind^="secondary"],
.stDownloadButton > button[kind^="secondary"], .stLinkButton > a {
  background: var(--surface); color: var(--ink); border: 1px solid var(--line);
}
.stButton > button[kind^="primary"], .stFormSubmitButton > button[kind^="primary"],
.stDownloadButton > button[kind^="primary"] {
  background: linear-gradient(135deg, var(--brand) 0%, var(--brand-2) 100%); border: none; color: #fff;
  box-shadow: 0 6px 16px rgba(14,124,102,.25);
}
.stButton > button[kind="tertiary"] { color: var(--brand); font-weight: 800; min-height: 30px; padding: 0 4px; }
.stButton > button[kind="tertiary"] p { color: var(--brand); }
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); }
.stButton > button:disabled, .stDownloadButton > button:disabled { opacity: .55; transform: none; box-shadow: none; }
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible,
input:focus-visible, textarea:focus-visible, [role="radio"]:focus-visible, summary:focus-visible {
  outline: 3px solid var(--amber) !important; outline-offset: 2px;
}
[data-testid="stForm"] .stRadio, [data-testid="stForm"] .stRadio > div,
[data-testid="stForm"] .stRadio [role="radiogroup"] { width: 100%; }
[data-testid="stForm"] div:has(> .stRadio) { width: 100% !important; }
[data-testid="stForm"] .stRadio [role="radiogroup"]:not([aria-orientation="horizontal"]) {
  display: flex; flex-direction: column; align-items: stretch;
}
[data-testid="stForm"] .stRadio [role="radiogroup"]:not([aria-orientation="horizontal"]) > label { max-width: none; box-sizing: border-box; }
[data-testid="stForm"] .stRadio [role="radiogroup"] label {
  border: 1px solid var(--line); border-radius: 12px; padding: 10px 14px; margin: 4px 0;
  background: var(--field); width: 100%; transition: all .12s ease;
}
[data-testid="stForm"] .stRadio [role="radiogroup"] label:hover { border-color: var(--hover-line); }
[data-testid="stForm"] .stRadio [role="radiogroup"] label:has(input:checked) {
  border-color: var(--brand); background: var(--brand-soft);
}
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 14px; background: var(--surface); }
[data-testid="stMetric"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
  padding: 14px 16px; box-shadow: var(--shadow);
}
button[role="tab"] p { font-weight: 700; }

/* ---------- ask box with its own scroll area ---------- */
.ask-head { display: flex; align-items: center; gap: 10px; margin: 20px 0 8px; }
.ask-ico { width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
  background: var(--blue-soft); font-size: 1.05rem; }
.ask-title { font-weight: 800; color: var(--ink); }
.ask-sub { color: var(--muted); font-size: .82rem; }
.st-key-qa_box { background: var(--paper); border-radius: 18px; margin-top: 4px; }
label[data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child:not([data-testid]) {
  background-color: var(--field); border-color: var(--muted);
}
.st-key-qa_box [data-testid="stChatMessage"] { margin-bottom: 8px; }
.qa-sep { border-top: 1px dashed var(--line); margin: 6px 0 12px; }

/* ---------- plan timeline & progress ---------- */
.panel {
  background: var(--surface); border: 1px solid var(--line); border-radius: 20px;
  padding: 18px; box-shadow: var(--shadow); margin-bottom: 10px;
}
.panel-h { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
.panel-title { font-weight: 800; font-size: 1rem; color: var(--ink); }
.tl-item { display: grid; grid-template-columns: 30px 1fr; gap: 10px; padding-bottom: 14px; position: relative; }
.tl-item:not(:last-child)::before {
  content: ""; position: absolute; left: 14px; top: 30px; bottom: 2px; width: 2px; background: var(--line);
}
.tl-dot { width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center;
  font-size: .8rem; font-weight: 800; background: var(--chip); color: var(--muted); z-index: 1; }
.tl-item.current .tl-dot { background: var(--brand); color: #fff; box-shadow: 0 0 0 4px var(--brand-soft); }
.tl-item.done .tl-dot { background: var(--amber); color: #0A4D41; }
.tl-name { font-weight: 700; font-size: .9rem; line-height: 1.3; color: var(--ink); }
.tl-meta { color: var(--muted); font-size: .76rem; margin-top: 4px; }
.bar { height: 7px; border-radius: 999px; background: var(--track); overflow: hidden; margin-top: 6px; }
.bar > span { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--brand), #22B892); }
.bar.mid > span { background: linear-gradient(90deg, #E39B2C, var(--amber)); }
.bar.low > span { background: linear-gradient(90deg, #C2493D, #E0715F); }
.empty { color: var(--muted); font-size: .88rem; line-height: 1.55; }
.status-row { display: grid; grid-template-columns: 1fr auto; align-items: center; gap: 4px 10px; margin: 10px 0 2px; }
.status-name { font-weight: 700; font-size: .88rem; color: var(--ink); }
.status-pill { border-radius: 999px; padding: 3px 9px; font-size: .72rem; font-weight: 800; white-space: nowrap; }
.status-mastered { background: var(--brand-soft); color: var(--brand); }
.status-getting { background: var(--amber-soft); color: var(--amber-ink); }
.status-practice { background: var(--red-soft); color: var(--red-ink); }
.status-row .bar { grid-column: 1 / -1; margin-top: 0; }

/* ---------- plans page ---------- */
.step-num { display: inline-grid; place-items: center; width: 30px; height: 30px; border-radius: 50%;
  background: var(--brand); color: #fff; font-weight: 800; font-size: .85rem; margin-right: 10px; }
.step-title { display: flex; align-items: center; font-weight: 800; font-size: 1.08rem; color: var(--ink); margin-bottom: 4px; }
.prep { margin: 6px 0 0; padding-left: 1.2rem; color: var(--ink); line-height: 1.6; font-size: .92rem; }
.prep li { margin: 3px 0; }
.links a { display: flex; align-items: center; gap: 8px; padding: 9px 12px; margin: 6px 0;
  border: 1px solid var(--line); border-radius: 12px; text-decoration: none; font-weight: 700;
  font-size: .88rem; background: var(--field); }
.links a:hover { border-color: var(--brand); background: var(--brand-soft); }
.links .host { color: var(--muted); font-weight: 500; font-size: .74rem; margin-left: auto; }
.book { display: flex; gap: 10px; align-items: flex-start; padding: 10px 12px; border-radius: 12px;
  background: var(--amber-soft); color: var(--amber-ink); font-size: .86rem; font-weight: 600; margin: 6px 0; }
.mini-h { font-weight: 800; font-size: .76rem; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); margin: 12px 0 4px; }

.finish {
  background: var(--finish); border: 1px solid var(--amber-line);
  border-radius: 20px; padding: 22px 24px; margin: 6px 0 14px; box-shadow: var(--shadow);
}
.finish h2 { margin: 0 0 4px; }
.finish p { margin: 0; color: var(--muted); }
.login-hero ul { margin: 14px 0 0; padding-left: 0; list-style: none; }
.login-hero li { margin: 9px 0; color: rgba(255,255,255,.92); }
.msg { line-height: 1.65; overflow-wrap: anywhere; }
.urdu { direction: rtl; text-align: right; font-family: "Noto Nastaliq Urdu", serif; line-height: 2.3; font-size: 1.08rem; }

@media (max-width: 760px) {
  .block-container { padding-left: .8rem; padding-right: .8rem; }
  [data-testid="stHorizontalBlock"] { flex-direction: column; }
  [data-testid="stHorizontalBlock"] > div { width: 100% !important; min-width: 100% !important; }
  .hero { padding: 18px; }
  .stApp .hero h1 { font-size: 1.35rem; }
  [data-testid="stChatMessage"]:has(.msg-label.you) { margin-left: 0; }
}
"""


def inject_theme():
    palette = THEMES["dark" if ss.dark else "light"]
    variables = ";".join(f"--{key}:{value}" for key, value in palette.items())
    scheme = "dark" if ss.dark else "light"
    st.markdown(
        f"<style>:root{{{variables};color-scheme:{scheme}}}{CSS}</style>", unsafe_allow_html=True
    )


inject_theme()

UI = {
    "en": {
        "diagnostic": "Answer a few quick questions so I can see what you already know.",
        "learning": "Learn, practise and ask questions. I adapt to how you are doing.",
        "done": "Lesson complete. Great work!",
        "steps": ["Quick check", "Learn & practise", "Finish"],
        "your_turn": "Your turn", "generated": "New AI-generated question: check with your teacher if unsure.",
        "ask_title": "Ask the tutor", "ask_sub": "Any question about your studies, in English or Urdu.",
        "ask_label": "Your question", "ask_ph": "e.g. Why do we cross multiply in a proportion?",
        "ask_btn": "Ask", "thinking": "Thinking…", "qa_empty": "Answers to your questions appear here.",
        "qa_title": "Your questions and answers",
        "plan": "Learning plan", "plan_empty": "Your plan appears after the quick check.",
        "plan_done": "Nothing left to learn here: you met the target.", "open_plan": "Open full plan & resources",
        "download": "Download plan (PDF)", "progress": "Your progress",
        "progress_empty": "Progress appears after your first answer.",
        "goal": "Your goal", "prereq": "Review first", "notified": "Teacher notified",
        "notified_body": "Your teacher can see that you asked for extra help on this topic.",
        "activity": "Agent activity", "of_target": "{v} · target {t}",
        "finished": "Lesson finished", "finished_sub": "Here is how you did.",
        "mastered_n": "Topics mastered", "revisit": "Ideas to revisit",
        "no_revisit": "No repeated misconceptions were found.", "next_up": "Practise next",
        "work": "Show your working (optional)", "sure": "How sure are you? (optional)",
        "check": "Check answer", "choose": "Choose one answer", "practise": "Practise",
        "resumed": "Welcome back! You are continuing a saved lesson.",
    },
    "ur": {
        "diagnostic": "چند مختصر سوالوں کے جواب دیں تاکہ معلوم ہو آپ پہلے سے کیا جانتے ہیں۔",
        "learning": "سیکھیں، مشق کریں اور سوال پوچھیں۔ میں آپ کی کارکردگی کے مطابق ڈھلتا ہوں۔",
        "done": "سبق مکمل۔ شاباش!",
        "steps": ["فوری جانچ", "سیکھیں اور مشق", "اختتام"],
        "your_turn": "آپ کی باری", "generated": "AI سے بنا نیا سوال: شک ہو تو استاد سے پوچھیں۔",
        "ask_title": "ٹیوٹر سے پوچھیں", "ask_sub": "پڑھائی کے بارے میں کوئی بھی سوال، اردو یا انگریزی میں۔",
        "ask_label": "آپ کا سوال", "ask_ph": "مثلاً تناسب میں کراس ضرب کیوں کرتے ہیں؟",
        "ask_btn": "پوچھیں", "thinking": "سوچ رہا ہوں…", "qa_empty": "آپ کے سوالوں کے جواب یہاں آئیں گے۔",
        "qa_title": "آپ کے سوال اور جواب",
        "plan": "تعلیمی منصوبہ", "plan_empty": "فوری جانچ کے بعد آپ کا منصوبہ یہاں آئے گا۔",
        "plan_done": "یہاں سیکھنے کو کچھ باقی نہیں: آپ ہدف تک پہنچ گئے۔", "open_plan": "مکمل منصوبہ اور وسائل",
        "download": "منصوبہ ڈاؤن لوڈ کریں (PDF)", "progress": "آپ کی پیش رفت",
        "progress_empty": "پہلے جواب کے بعد پیش رفت نظر آئے گی۔",
        "goal": "آپ کا ہدف", "prereq": "پہلے دہرائیں", "notified": "استاد کو اطلاع دی گئی",
        "notified_body": "آپ کے استاد دیکھ سکتے ہیں کہ آپ نے اس موضوع پر مزید مدد مانگی ہے۔",
        "activity": "ایجنٹ سرگرمی", "of_target": "{v} · ہدف {t}",
        "finished": "سبق مکمل", "finished_sub": "آپ کی کارکردگی یہ رہی۔",
        "mastered_n": "عبور حاصل موضوعات", "revisit": "دوبارہ دیکھنے والے تصورات",
        "no_revisit": "کوئی بار بار ہونے والی غلط فہمی نہیں ملی۔", "next_up": "اگلی مشق",
        "work": "اپنا حل یا طریقہ لکھیں (اختیاری)", "sure": "آپ کو اپنے جواب پر کتنا یقین ہے؟ (اختیاری)",
        "check": "جواب چیک کریں", "choose": "ایک جواب چنیں", "practise": "مشق کریں",
        "resumed": "خوش آمدید! آپ محفوظ کیا گیا سبق جاری رکھ رہے ہیں۔",
    },
}

AGENTS = {
    "teacher": ("📘", {"en": "Tutor", "ur": "ٹیوٹر"}, "tutor"),
    "evaluator": ("🧮", {"en": "Feedback", "ur": "جائزہ"}, "feedback"),
    "diagnostician": ("🔍", {"en": "Feedback", "ur": "جائزہ"}, "feedback"),
    "planner": ("🗺️", {"en": "Planner", "ur": "منصوبہ ساز"}, "planner"),
    "assessor": ("📝", {"en": "Question", "ur": "سوال"}, "question"),
    "safety": ("🛟", {"en": "Safety", "ur": "حفاظت"}, "safety"),
    "student": ("🙂", {"en": "You", "ur": "آپ"}, "you"),
}
PAGES = {
    "lesson": "📘 Lesson", "plans": "🗺️ My plans", "progress": "📈 My progress",
    "test": "📝 Pre/post test", "feedback": "💬 Feedback",
}


# ====================================================================== helpers
def esc(value):
    return html.escape(str(value))


def card(title, body, status=None, accent=False):
    status_html = (
        f'<div class="status-pill {esc(status["class"])}">{esc(status["text"])}</div>' if status else ""
    )
    st.markdown(
        f'<div class="ta-card{" accent" if accent else ""}"><div class="ta-card-title">{esc(title)}</div>'
        f'{status_html}<div class="ta-card-body">{esc(body).replace(chr(10), "<br>")}</div></div>',
        unsafe_allow_html=True,
    )


def hero(title, subtitle="", chips=(), steps_html="", rtl=False):
    chips_html = "".join(f'<span class="chip">{esc(c)}</span>' for c in chips)
    st.markdown(
        f'<div class="hero"{" dir=rtl" if rtl else ""}>'
        + (f'<div class="chips">{chips_html}</div>' if chips_html else "")
        + f"<h1>{esc(title)}</h1>"
        + (f"<p>{esc(subtitle)}</p>" if subtitle else "")
        + steps_html + "</div>",
        unsafe_allow_html=True,
    )


def stepper_html(labels, active_index):
    parts = []
    for i, label in enumerate(labels):
        cls = "done" if i < active_index else ("active" if i == active_index else "")
        mark = "✓" if i < active_index else str(i + 1)
        parts.append(f'<span class="step {cls}"><span class="n">{mark}</span>{esc(label)}</span>')
    return f'<div class="stepper">{"".join(parts)}</div>'


def bar_class(value):
    return "" if value >= config.MASTERY_THRESHOLD else ("mid" if value >= 0.5 else "low")


def status_html(name, value):
    value = max(0.0, min(1.0, float(value)))
    if value >= config.MASTERY_THRESHOLD:
        text, cls = "Mastered", "status-mastered"
    elif value >= 0.50:
        text, cls = "Getting there", "status-getting"
    else:
        text, cls = "Needs practice", "status-practice"
    return (
        f'<div class="status-row"><div class="status-name">{esc(name)}</div>'
        f'<div class="status-pill {cls}">{text} · {value:.0%}</div>'
        f'<div class="bar {bar_class(value)}"><span style="width:{value:.0%}"></span></div></div>'
    )


def topic_name(topic_key, lang):
    name = CUR["topics"][topic_key]["name"]
    return name if isinstance(name, str) else name.get(lang) or name["en"]


def misconception_label(tag):
    category = diagnostics.TAG_TO_CATEGORY.get(tag)
    text = str(tag).replace("_", " ")
    if category and category in diagnostics.CATEGORY_LABELS:
        return f"{text} ({diagnostics.CATEGORY_LABELS[category]})"
    return text


def plan_timeline(v, lang):
    u = UI[lang]
    plan = v.get("plan") or []
    if not plan:
        text = u["plan_done"] if v["mode"] == "done" else u["plan_empty"]
        return f'<div class="empty">{esc(text)}</div>'
    target = config.MASTERY_THRESHOLD
    items = []
    for i, key in enumerate(plan, start=1):
        value = float(v["mastery"].get(key, config.PRIOR_MASTERY))
        state = "done" if value >= target else ("current" if key == v.get("current") else "")
        dot = "✓" if state == "done" else str(i)
        meta = u["of_target"].format(v=f"{value:.0%}", t=f"{target:.0%}")
        items.append(
            f'<div class="tl-item {state}"><div class="tl-dot">{dot}</div><div>'
            f'<div class="tl-name">{esc(topic_name(key, lang))}</div>'
            f'<div class="bar {bar_class(value)}"><span style="width:{value:.0%}"></span></div>'
            f'<div class="tl-meta">{esc(meta)}</div></div></div>'
        )
    return f'<div class="tl">{"".join(items)}</div>'


def show(text, lang=None):
    """Render tutor text as escaped HTML, keeping only **bold**, _italic_ and line breaks.

    Markdown is not parsed: OCR'd textbook passages contain stray '#', '=' and '-' lines
    that markdown would turn into giant headings.
    """
    body = re.sub(r"\*\*(.+?)\*\*", lambda m: f"<b>{m.group(1)}</b>", esc(str(text)))
    body = re.sub(r"(?<!\w)_(.+?)_(?!\w)", lambda m: f"<i>{m.group(1)}</i>", body)
    body = body.replace(chr(10), "<br>")
    cls = "urdu" if (lang or ss.s["language"]) == "ur" else "msg"
    st.markdown(f'<div class="{cls}">{body}</div>', unsafe_allow_html=True)


CITATION = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


def numbered_citations(text, sources):
    """Replace chunk-ID citations with [1], [2]… matching the numbered source list."""
    number = {}
    for i, source in enumerate(sources, start=1):
        number.setdefault(str(source.get("chunk_id") or source["id"]), i)
        number.setdefault(str(source["id"]), i)
    return CITATION.sub(lambda m: f"[{number[m.group(1)]}]" if m.group(1) in number else m.group(0), text)


def short_source(source, limit=80):
    text = str(source).split(" (")[0].strip() or str(source)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def message(m, lang):
    icon, names, cls = AGENTS.get(m["agent"], ("🎓", {"en": "TaleemAI", "ur": "TaleemAI"}, "question"))
    sources = m.get("sources") or []
    with st.chat_message("user" if m["agent"] == "student" else "assistant", avatar=icon):
        st.markdown(f'<span class="msg-label {cls}">{esc(names[lang])}</span>', unsafe_allow_html=True)
        show(numbered_citations(m["text"], sources), lang)
        if sources:
            items = "<br>".join(
                f"[{i}] {esc(short_source(x['source']))} <span style='opacity:.6'>({esc(x['id'])})</span>"
                for i, x in enumerate(sources, start=1)
            )
            st.markdown(f'<div class="sources">📎 {items}</div>', unsafe_allow_html=True)


def _set_authenticated_user(user):
    ss.user_id = user["id"]
    ss.username = user["username"]
    ss.role = user["role"]
    for key in ("s", "lid", "tr", "turn", "qa_turns", "resumed", "nav"):
        ss.pop(key, None)


def _sign_out():
    dark = ss.get("dark", False)
    ss.clear()
    ss.dark = dark


# ---------------------------------------------------------------- lesson control
def step(**kw):
    """Run one graph turn; remember which messages belong to it."""
    ss.turn = ss.get("turn", 0) + 1
    if kw.get("question"):
        ss.tr.append({"agent": "student", "text": kw["question"], "sources": [], "turn": ss.turn})
        ss.qa_turns = ss.get("qa_turns", []) + [ss.turn]
    ss.s = graph.run_turn(ss.s, **kw)
    pending = graph.view(ss.s)["pending"]
    for m in ss.s["out"]:
        if m["agent"] == "assessor" and pending:
            # Keep the question itself in the history, not just "Practice question".
            m = {**m, "text": f"{m['text']}\n\n{pending['text']}"}
        ss.tr.append({**m, "turn": ss.turn})
    store.save(ss.lid, ss.s, owner_id=ss.user_id)
    store.record_escalations(ss.user_id, ss.lid, ss.s)


def start_lesson(grade, subject, topic, lang, goal=None, use_profile=True):
    ss.lid, ss.tr, ss.turn, ss.qa_turns, ss.resumed = uuid.uuid4().hex, [], 0, [], False
    profile = store.load_profile(ss.user_id) if use_profile else None
    ss.s = graph.init_state(grade, subject, topic, lang, goal=goal or None, profile=profile)
    step()
    ss.nav = "lesson"


def _start_from_setup():
    start_lesson(ss.sel_grade, ss.sel_subject, ss.sel_topic, ss.sel_lang,
                 goal=(ss.get("sel_goal") or "").strip() or None,
                 use_profile=ss.get("sel_profile", True))


def _practise(topic, grade):
    subject = CUR["topics"][topic]["subject"]
    ss.sel_grade, ss.sel_subject, ss.sel_topic = grade, subject, topic
    start_lesson(grade, subject, topic, ss.get("sel_lang", "en"))


def practise_button(topic, key, label=None, grade=None, kind="tertiary", stretch=False):
    """A link that starts a lesson on this topic (at the learner's grade when offered)."""
    lang = ss.get("sel_lang", "en")
    chosen = catalog.best_grade(topic, grade or ss.get("sel_grade"))
    st.button(
        label or f"{UI[lang]['practise']} {topic_name(topic, lang)} →",
        key=key, type=kind, disabled=chosen is None, on_click=_practise, args=(topic, chosen),
        help=None if chosen else "No textbook is available for this topic yet.",
        width="stretch" if stretch else "content",
    )


def _resume(lesson):
    state = lesson["state"]
    ss.s, ss.lid, ss.tr, ss.turn, ss.qa_turns, ss.resumed = state, lesson["id"], [], 0, [], True
    if state.get("topic") in CUR["topics"]:
        ss.sel_lang = state.get("language", "en")
        grade, subject = state.get("grade"), state.get("subject")
        if grade in catalog.grades() and subject in catalog.subjects(grade):
            ss.sel_grade, ss.sel_subject = grade, subject
            if state["topic"] in catalog.topics(grade, subject):
                ss.sel_topic = state["topic"]
    ss.nav = "lesson"


def _open_plan(lesson_id):
    ss.plan_pick, ss.nav = lesson_id, "plans"


def plan_download(state, key, kind="primary"):
    lang = state.get("language", "en")
    ready = state.get("mode") != "diagnostic"
    st.download_button(
        f"⬇️ {UI[lang]['download']}",
        data=plan_pdf.build_plan_pdf(state, ss.username, lang) if ready else b"",
        file_name=f"taleemai-plan-{state.get('topic', 'lesson')}.pdf",
        mime="application/pdf", type=kind, width="stretch", disabled=not ready, key=key,
    )


BRAND = (
    '<div class="brand"><div class="brand-mark">T</div><div>'
    '<div class="brand-name">TaleemAI</div>'
    '<div class="brand-tag">Maths &amp; Science</div></div></div>'
)


def top_bar(with_nav=True):
    """Brand, page navigation, theme switch and sign out, always at the top."""
    with st.container(key="topbar"):
        cols = st.columns([1.15, 5.6, 0.95, 1.35, 0.9], vertical_alignment="center")
        cols[0].markdown(BRAND, unsafe_allow_html=True)
        if with_nav:
            if ss.get("nav") not in PAGES:
                ss.nav = "lesson"
            cols[1].radio("Go to", list(PAGES), format_func=PAGES.get, horizontal=True,
                          key="nav", label_visibility="collapsed")
        cols[2].toggle("🌙 Dark", key="dark")
        if "user_id" in ss:
            llm_on = llm.available()
            cols[3].markdown(
                f'<div class="user-chip"><div class="avatar">{esc(ss.username[:1].upper())}</div><div>'
                f'<div class="user-name">{esc(ss.username)}</div>'
                f'<span class="pill {"on" if llm_on else "off"}">'
                f'{"● AI tutor on" if llm_on else "○ Offline mode"}</span></div></div>',
                unsafe_allow_html=True,
            )
            cols[4].button("Sign out", key="sign_out", on_click=_sign_out, width="stretch")


def _valid(key, options):
    if not options:
        return
    if ss.get(key) not in options:
        ss[key] = options[0]


def setup_bar(start=True):
    """Language, grade, subject and topic pickers. Only combinations with an ingested textbook appear."""
    grades = catalog.grades()
    _valid("sel_lang", ["en", "ur"])
    _valid("sel_grade", grades)
    _valid("sel_subject", catalog.subjects(ss.sel_grade))
    _valid("sel_topic", catalog.topics(ss.sel_grade, ss.sel_subject))
    with st.container(key="setup"):
        widths = [1, 0.9, 1.15, 2.1, 2.1, 1.25] if start else [1, 0.9, 1.15, 2.6]
        cols = st.columns(widths, vertical_alignment="bottom")
        # Unkeyed widgets driven by plain session values, so links elsewhere can change
        # the selection and it survives visits to pages without the pickers.
        ss.sel_lang = cols[0].selectbox("Language", ["en", "ur"], index=["en", "ur"].index(ss.sel_lang),
                                        format_func=lambda x: {"en": "English", "ur": "اردو"}[x])
        ss.sel_grade = cols[1].selectbox("Grade", grades, index=grades.index(ss.sel_grade),
                                         format_func=lambda g: f"Grade {g}")
        _valid("sel_subject", catalog.subjects(ss.sel_grade))
        subjects = catalog.subjects(ss.sel_grade)
        ss.sel_subject = cols[2].selectbox("Subject", subjects, index=subjects.index(ss.sel_subject))
        _valid("sel_topic", catalog.topics(ss.sel_grade, ss.sel_subject))
        topics = catalog.topics(ss.sel_grade, ss.sel_subject)
        ss.sel_topic = cols[3].selectbox("Topic", topics, index=topics.index(ss.sel_topic),
                                         format_func=lambda k, lang=ss.sel_lang: topic_name(k, lang))
        if start:
            cols[4].text_input(
                "Your goal (optional)", key="sel_goal", max_chars=graph.GOAL_MAX_CHARS,
                placeholder="e.g. solve equations with negative numbers",
                help="Do not include your name, phone number, school, or address.",
            )
            cols[5].button("Start lesson ▶", type="primary", width="stretch", on_click=_start_from_setup)
            ss.setdefault("sel_profile", True)
            st.checkbox("Continue from my saved progress", key="sel_profile",
                        help="Uses your mastery estimates from earlier lessons.")
        if catalog.notes_only():
            st.caption("No textbooks are installed, so every topic is taught from the stored notes.")


# ====================================================================== login
if "user_id" not in ss:
    top_bar(with_nav=False)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown(
            '<div class="hero login-hero">'
            '<div class="chips"><span class="chip">Grades 6–10</span><span class="chip">English · اردو</span></div>'
            "<h1>Learn at your own pace with TaleemAI</h1>"
            "<p>An AI tutor that checks what you already know, builds a plan just for you, "
            "and explains every idea from your course notes.</p>"
            "<ul><li>🔍 A quick check finds your gaps</li>"
            "<li>🗺️ A personal learning plan with study links, saved and downloadable</li>"
            "<li>📘 Explanations with sources, in English or Urdu</li>"
            "<li>💬 Ask the tutor anything about your studies</li></ul></div>",
            unsafe_allow_html=True,
        )
    with right:
        login_tab, register_tab = st.tabs(["Log in", "Create student account"])
        with login_tab:
            with st.form("login_form"):
                login_username = st.text_input("Username")
                login_password = st.text_input("Password", type="password")
                login_submitted = st.form_submit_button("Log in", type="primary", width="stretch")
            if login_submitted:
                try:
                    normalized = auth.normalize_username(login_username)
                except ValueError:
                    st.error("Enter a valid username and password.")
                else:
                    key = auth.rate_bucket_key("ui-login", normalized)
                    if not store.consume_rate_limit(
                        key, config.AUTH_LOGIN_LIMIT, config.AUTH_RATE_WINDOW_SECONDS
                    ):
                        st.error("Too many sign-in attempts. Try again later.")
                    else:
                        user = auth.authenticate(normalized, login_password)
                        if user is None:
                            store.log_event(
                                None, "auth.login_failed", "authentication", outcome="failure"
                            )
                            st.error("Username or password is incorrect.")
                        else:
                            store.log_event(
                                user["id"], "auth.login_succeeded",
                                "authentication", user["id"],
                            )
                            _set_authenticated_user(user)
                            st.rerun()

        with register_tab:
            with st.form("register_form"):
                register_username = st.text_input("Choose a username")
                register_password = st.text_input("Choose a password", type="password")
                confirm_password = st.text_input("Confirm password", type="password")
                register_submitted = st.form_submit_button("Create account", type="primary", width="stretch")
            if register_submitted:
                try:
                    normalized = auth.normalize_username(register_username)
                    if register_password != confirm_password:
                        raise ValueError("Passwords do not match.")
                    key = auth.rate_bucket_key("ui-register", normalized)
                    if not store.consume_rate_limit(
                        key, config.AUTH_REGISTER_LIMIT, config.AUTH_RATE_WINDOW_SECONDS
                    ):
                        st.error("Too many account attempts. Try again later.")
                    else:
                        user = auth.register_student(normalized, register_password)
                        store.log_event(
                            user["id"], "auth.login_succeeded",
                            "authentication", user["id"],
                        )
                        _set_authenticated_user(user)
                        st.rerun()
                except store.UserExistsError:
                    st.error("That username is unavailable.")
                except ValueError as exc:
                    st.error(str(exc))
        st.caption("Your learning activity stays private to your account.")
    st.stop()


# ====================================================================== teacher
if ss.role != "student":
    top_bar(with_nav=False)
    hero("Teacher dashboard", f"Signed in as {ss.username} · {ss.role}",
         chips=("Escalations", "Class overview", "Study results"))
    esc_tab, class_tab, study_tab, audit_tab = st.tabs(
        ["Escalations", "Class overview", "Study results", "Audit"]
    )
    with esc_tab:
        show_all = st.toggle("Show handled escalations", value=False)
        escalations = store.list_escalations(None if show_all else "open")
        store.log_event(ss.user_id, "escalations.viewed", "escalation")
        if not escalations:
            st.success("No open escalations.")
        for item in escalations:
            label = (
                f"Safety · severity {item['severity']} · {', '.join(item['categories'])}"
                if item["kind"] == "safety"
                else "Academic · stuck after repeated re-teaching"
            )
            topic_label = topic_name(item["topic"], "en") if item["topic"] in CUR["topics"] else "—"
            with st.container(border=True):
                st.markdown(f"**{'🛟' if item['kind'] == 'safety' else '📚'} {esc(label)}**")
                st.caption(
                    f"Student: {item['student'] or 'unknown'} · Topic: {topic_label} · "
                    f"Raised: {item['created_at'][:16].replace('T', ' ')} UTC · Status: {item['status']}"
                    + (f" (by {item['handled_by']})" if item["handled_by"] else "")
                )
                if item["status"] != "resolved":
                    c1, c2 = st.columns(2)
                    if item["status"] == "open" and c1.button("Acknowledge", key=f"ack-{item['id']}"):
                        store.update_escalation(item["id"], "acknowledged", ss.user_id)
                        st.rerun()
                    if c2.button("Mark resolved", key=f"res-{item['id']}"):
                        store.update_escalation(item["id"], "resolved", ss.user_id)
                        st.rerun()
        st.caption(
            "Records hold categories and topics only, never the learner's words. "
            "Follow your school's safeguarding procedure for safety escalations."
        )
    with class_tab:
        summary = store.class_summary()
        st.metric("Learners with saved sessions", summary["learners"])
        if summary["topics"]:
            st.markdown("#### Mastery by topic")
            st.dataframe(
                [
                    {
                        "Topic": topic_name(row["topic"], "en"),
                        "Learners": row["learners"],
                        "Mean mastery": f"{row['mean_mastery']:.0%}",
                        "Mastered (≥85%)": row["mastered"],
                    }
                    for row in summary["topics"] if row["topic"] in CUR["topics"]
                ],
                hide_index=True, width="stretch",
            )
        if summary["misconceptions"]:
            st.markdown("#### Most common misconceptions")
            st.dataframe(
                [
                    {
                        "Topic": topic_name(row["topic"], "en") if row["topic"] in CUR["topics"] else row["topic"],
                        "Misconception": misconception_label(row["tag"]),
                        "Times seen": row["count"],
                        "Learners": row["learners"],
                    }
                    for row in summary["misconceptions"][:20]
                ],
                hide_index=True, width="stretch",
            )
        else:
            st.info("No misconceptions recorded yet.")
        st.caption("Aggregated across learners; no individual answers or text are shown.")
    with study_tab:
        result = study.summarize(store.study_data())

        def fmt(block, pct=True):
            if not block:
                return "—"
            sd = f" (SD {block['sd']:.2f})" if block["sd"] is not None else ""
            return (f"{block['mean']:.0%}" if pct else f"{block['mean']:.1f}") + sd + f", n={block['n']}"

        c1, c2, c3 = st.columns(3)
        c1.metric("Paired pre/post tests", result["paired_tests"])
        c2.metric("Mean gain", fmt(result["gain"]))
        c3.metric("Mean SUS score", fmt(result["sus"], pct=False))
        st.write(
            f"Pre-test mean: {fmt(result['pre'])} · Post-test mean: {fmt(result['post'])} · "
            f"Normalised gain: {fmt(result['normalized_gain'])}"
        )
        st.write(
            f"Improved: {result['improved']} · Unchanged: {result['unchanged']} · "
            f"Declined: {result['declined']}"
        )
        st.caption(
            "Small, uncontrolled samples cannot show that TaleemAI causes learning gains. "
            "Run `python scripts/study_report.py` for the full report."
        )
    with audit_tab:
        audit = store.verify_audit_chain()
        if audit["valid"]:
            st.success(f"Audit chain verified ({audit['entries_checked']} entries).")
        else:
            st.error("The audit chain failed verification.")
        st.caption("This view verifies audit integrity and does not expose learner text.")
    st.stop()


# ====================================================================== student pages
# Keep the lesson pickers' values while on pages that do not show them
# (Streamlit otherwise forgets a widget's value when the widget is not rendered).
for _key in ("sel_goal", "sel_profile"):
    if _key in ss:
        ss[_key] = ss[_key]
top_bar()
page = ss.nav
lang = ss.get("sel_lang", "en") if ss.get("sel_lang") in UI else "en"


def lesson_label(lesson, current_id=None):
    state = lesson["state"]
    topic = state.get("topic")
    name = topic_name(topic, "en") if topic in CUR["topics"] else str(topic)
    status = {"diagnostic": "quick check", "done": "complete"}.get(state.get("mode"), "in progress")
    current = " · current" if lesson["id"] == current_id else ""
    return f"{lesson['updated'][:10]} · Grade {state.get('grade')} · {name} · {status}{current}"


# ---------------------------------------------------------------- my plans
if page == "plans":
    lessons = [item for item in store.list_lessons(ss.user_id) if item["state"].get("topic") in CUR["topics"]]
    if not lessons:
        hero("My learning plans", "Your plans are saved here after you start a lesson.")
        card("No plans yet", "Start a lesson: after the quick check, your plan, preparation steps "
             "and study links appear here and stay saved.")
        st.button("Go to Lesson →", type="primary", on_click=lambda: ss.update(nav="lesson"))
        st.stop()
    ids = [item["id"] for item in lessons]
    if ss.get("plan_pick") not in ids:
        ss.plan_pick = ss.get("lid") if ss.get("lid") in ids else ids[0]
    chosen = next(item for item in lessons if item["id"] == ss.plan_pick)
    state = chosen["state"]
    plang = state.get("language", "en") if state.get("language") in UI else "en"
    hero(
        topic_name(state["topic"], plang),
        "Your saved plan: what to study, how to prepare and where to find help.",
        chips=(f"Grade {state.get('grade')}", state.get("subject", ""),
               {"diagnostic": "Quick check", "done": "Complete"}.get(state.get("mode"), "In progress"),
               f"Saved {chosen['updated'][:10]}"),
    )
    pick_col, a, b = st.columns([3, 1.2, 1.2], vertical_alignment="bottom")
    picked = pick_col.selectbox(f"Choose a plan ({len(lessons)} saved)", ids, index=ids.index(ss.plan_pick),
                                format_func=lambda i, cur=ss.get("lid"): lesson_label(
                                    next(x for x in lessons if x["id"] == i), cur))
    if picked != ss.plan_pick:
        ss.plan_pick = picked
        st.rerun()
    with a:
        if chosen["id"] == ss.get("lid"):
            st.button("Back to lesson →", width="stretch", on_click=lambda: ss.update(nav="lesson"))
        elif state.get("mode") != "done":
            st.button("Continue this lesson →", width="stretch", on_click=_resume, args=(chosen,))
        else:
            practise_button(state["topic"], "plan-again", label="Practise again →",
                            grade=state.get("grade"), kind="secondary", stretch=True)
    with b:
        plan_download(state, key="plan-pdf")

    steps = resources.plan_steps(state)
    mastery = state.get("mastery") or {}
    if state.get("mode") == "diagnostic":
        st.info("The quick check is not finished yet, so this plan shows only the lesson topic. "
                "Finish the check to get your personalised steps.")
    st.markdown('<div class="section-h">Step-by-step plan</div>', unsafe_allow_html=True)
    for index, topic in enumerate(steps, start=1):
        value = float(mastery.get(topic, config.PRIOR_MASTERY))
        with st.container(border=True, key=f"plan-step-{index}"):
            left, right = st.columns([3, 2], gap="large")
            with left:
                st.markdown(
                    f'<div class="step-title"><span class="step-num">{index}</span>'
                    f'{esc(topic_name(topic, plang))}</div>' + status_html("Mastery", value)
                    + '<div class="mini-h">How to prepare</div><ol class="prep"'
                    + (' dir="rtl"' if plang == "ur" else "") + ">"
                    + "".join(f"<li>{esc(item)}</li>" for item in
                              resources.prepare(topic, plang, mastery, state.get("grade"), notes_below=True))
                    + "</ol>",
                    unsafe_allow_html=True,
                )
            with right:
                books = resources.reading(topic, state.get("grade"))
                if books:
                    st.markdown('<div class="mini-h">Your textbook</div>' + "".join(
                        f'<div class="book">📗 <span>{esc(row["title"])}'
                        + (f' · {row["pages"]} pages' if row["pages"] else "") + "</span></div>"
                        for row in books
                    ), unsafe_allow_html=True)
                st.markdown('<div class="mini-h">Helpful links</div><div class="links">' + "".join(
                    f'<a href="{esc(link["url"])}" target="_blank" rel="noopener">↗ {esc(link["label"])}'
                    f'<span class="host">{esc(link["url"].split("/")[2].replace("www.", ""))}</span></a>'
                    for link in resources.links(topic, plang)
                ) + "</div>", unsafe_allow_html=True)
                practise_button(topic, f"plan-practise-{index}", grade=state.get("grade"),
                                kind="primary", stretch=True)
            notes = resources.notes(topic, plang)
            if notes:
                with st.expander("📘 TaleemAI lesson notes for this step"):
                    for note in notes:
                        show(note, plang)
    misconceptions = [m for m in state.get("misconceptions") or []
                      if isinstance(m, dict) and m.get("topic") in CUR["topics"]]
    if misconceptions:
        card("Ideas to revisit", "\n".join(sorted({
            f"• {topic_name(m['topic'], plang)}: {misconception_label(m['tag'])}" for m in misconceptions
        })))
    st.caption("Links open outside TaleemAI. Wikipedia articles were checked when this list was made; "
               "the other links are searches. Ask your teacher if something there disagrees with your textbook.")
    st.stop()

# ---------------------------------------------------------------- my progress
if page == "progress":
    profile = store.load_profile(ss.user_id)
    hero("My progress", "Saved across all your lessons.", chips=(ss.username,))
    c1, c2, c3 = st.columns(3)
    known = {k: v for k, v in profile["mastery"].items() if k in CUR["topics"]}
    c1.metric("Lessons started", profile["sessions"])
    c2.metric("Topics practised", len(known))
    c3.metric("Topics mastered", sum(v >= config.MASTERY_THRESHOLD for v in known.values()))
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown('<div class="section-h">Mastery by topic</div>', unsafe_allow_html=True)
        if not known:
            card("No progress yet", "Start a lesson to build your learning profile.")
        for topic_key, value in sorted(known.items(), key=lambda kv: kv[1]):
            row_l, row_r = st.columns([4, 1.3], vertical_alignment="center")
            row_l.markdown(status_html(topic_name(topic_key, lang), value), unsafe_allow_html=True)
            with row_r:
                practise_button(topic_key, f"prog-{topic_key}", label="Practise →")
    with right:
        todo = sorted((k for k, v in known.items() if v < config.MASTERY_THRESHOLD and catalog.offered(k)),
                      key=known.get)
        fresh = [t for _, _, t in catalog.offerings() if t not in known]
        suggestions = list(dict.fromkeys(todo + fresh))[:3]
        if suggestions:
            st.markdown('<div class="ta-card accent"><div class="ta-card-title">Suggested next topics</div>'
                        '<div class="ta-card-body">Your weakest topics first, then new ones.</div></div>',
                        unsafe_allow_html=True)
            for i, topic_key in enumerate(suggestions):
                practise_button(topic_key, f"suggest-{topic_key}", kind="primary" if i == 0 else "secondary",
                                stretch=True)
        if profile["misconceptions"]:
            st.markdown('<div class="section-h" style="margin-top:16px">Ideas to revisit</div>',
                        unsafe_allow_html=True)
            for i, m in enumerate(profile["misconceptions"][:8]):
                if m["topic"] not in CUR["topics"]:
                    continue
                row_l, row_r = st.columns([4, 1.4], vertical_alignment="center")
                row_l.markdown(
                    f'<div class="ta-card-body">• <b>{esc(topic_name(m["topic"], lang))}</b>: '
                    f'{esc(misconception_label(m["tag"]))} (×{m["count"]})</div>', unsafe_allow_html=True)
                with row_r:
                    practise_button(m["topic"], f"revisit-{i}", label="Practise →")
        st.button("🗺️ See my saved plans", width="stretch", on_click=lambda: ss.update(nav="plans"))
    st.stop()

# ---------------------------------------------------------------- pre/post test
if page == "test":
    setup_bar(start=False)
    topic = ss.sel_topic
    hero("Pre-test and post-test",
         "Take the pre-test before learning a topic and the post-test afterwards. "
         "No hints or feedback are given during the test.",
         chips=(topic_name(topic, lang),))
    history = store.assessments_for(ss.user_id, topic)
    has_pre = any(h["kind"] == "pre" for h in history)
    kind = "post" if has_pre else "pre"
    if history:
        card("Your results for this topic", "\n".join(
            f"• {h['kind']}-test: {h['score']}/{h['total']} ({h['created_at'][:10]})" for h in history
        ))
    key = f"exam-{topic}-{kind}"
    if key not in ss:
        ss[key] = study.exam_questions(topic)
    questions = ss[key]
    st.markdown(f"#### {esc(topic_name(topic, lang))} · {kind}-test ({len(questions)} questions)")
    with st.form(key + "-form"):
        choices = []
        for i, q in enumerate(questions):
            st.markdown(f"**{i + 1}.** {esc(q['q'][lang] if isinstance(q['q'], dict) else q['q'])}")
            choices.append(st.radio(
                f"Question {i + 1}", range(len(q["options"])),
                format_func=lambda j, q=q: (q["options"][j]["t"][lang]
                                            if isinstance(q["options"][j]["t"], dict)
                                            else q["options"][j]["t"]),
                index=None, key=f"{key}-{i}", label_visibility="collapsed",
            ))
        if st.form_submit_button(f"Submit {kind}-test", type="primary"):
            if any(c is None for c in choices):
                st.error("Please answer every question.")
            else:
                score, total = study.score_exam(questions, choices)
                store.record_assessment(ss.user_id, topic, kind, score, total)
                ss.pop(key, None)
                st.success(f"Recorded: {score}/{total}.")
                st.rerun()
    st.stop()

# ---------------------------------------------------------------- feedback
if page == "feedback":
    hero("Feedback survey",
         "10 short statements (System Usability Scale). 1 = strongly disagree, "
         "5 = strongly agree. Anonymous to your teacher.")
    with st.form("sus-form"):
        answers = [
            st.radio(item[lang], [1, 2, 3, 4, 5], horizontal=True, index=None, key=f"sus-{i}")
            for i, item in enumerate(study.SUS_ITEMS)
        ]
        if st.form_submit_button("Submit feedback", type="primary"):
            if any(a is None for a in answers):
                st.error("Please answer all ten statements.")
            else:
                store.record_usability(ss.user_id, answers, study.sus_score(answers))
                st.success("Thank you! Your feedback was recorded.")
    st.stop()


# ====================================================================== lesson
setup_bar(start=True)

if "s" not in ss:
    hero(
        f"Welcome, {ss.username} 👋",
        "Choose your grade, subject and topic above, add a goal if you like, then press Start lesson.",
        chips=("Grades 6–10", "Maths & Science", "English · اردو"),
    )
    c1, c2, c3 = st.columns(3)
    for col, (ico, title, body) in zip((c1, c2, c3), (
        ("🔍", "1 · Quick check", "A few questions show what you already know, so you don't repeat it."),
        ("🗺️", "2 · Your plan", "Step-by-step plan with preparation tips and study links, saved under My plans."),
        ("📘", "3 · Learn & ask", "Explanations with sources, practice that adapts, and a tutor you can ask."),
    )):
        with col:
            st.markdown(
                f'<div class="ta-card feature"><div class="ico">{ico}</div>'
                f'<div class="ta-card-title">{esc(title)}</div>'
                f'<div class="ta-card-body">{esc(body)}</div></div>',
                unsafe_allow_html=True,
            )
    st.stop()

L = ss.s["language"]
u = UI[L]
v = graph.view(ss.s)
active_step = {"diagnostic": 0, "learning": 1}.get(ss.s["mode"], 2)
current_topic = v["current"] or ss.s["topic"]
qa_turns = set(ss.get("qa_turns", []))

hero(
    topic_name(current_topic, L),
    u[v["mode"]] if v["mode"] in u else u["learning"],
    chips=(f"Grade {ss.s['grade']}", ss.s["subject"], "English" if L == "en" else "اردو"),
    steps_html=stepper_html(u["steps"], active_step),
    rtl=L == "ur",
)

main, side = st.columns([2.15, 1], gap="large")

with main:
    if ss.get("resumed") and not ss.tr:
        card("👋", u["resumed"], accent=True)
    # The open question is shown in the answer card below, so skip its history bubble.
    open_question = next(
        (i for i in range(len(ss.tr) - 1, -1, -1) if ss.tr[i]["agent"] == "assessor"), None
    ) if v["pending"] else None
    for i, m in enumerate(ss.tr):
        if i != open_question and m.get("turn") not in qa_turns:
            message(m, L)

    if v["mode"] == "done":
        mastery_now = ss.s["mastery"]
        mastered = sum(value >= config.MASTERY_THRESHOLD for value in mastery_now.values())
        st.markdown(
            f'<div class="finish"><h2>🏁 {esc(u["finished"])}</h2><p>{esc(u["finished_sub"])}</p></div>',
            unsafe_allow_html=True,
        )
        st.metric(u["mastered_n"], f"{mastered} / {len(mastery_now)}" if mastery_now else "0")
        misconceptions = [item for item in ss.s.get("misconceptions", [])
                          if isinstance(item, dict) and item.get("topic") in CUR["topics"]]
        card(u["revisit"], "\n".join(sorted({
            f"• {topic_name(item['topic'], L)}: {misconception_label(item['tag'])}" for item in misconceptions
        })) if misconceptions else u["no_revisit"])
        grade_now, subject_now = ss.s["grade"], ss.s["subject"]
        nexts = [t for t in catalog.topics(grade_now, subject_now) if t != ss.s["topic"]
                 and float(mastery_now.get(t, 0)) < config.MASTERY_THRESHOLD][:3]
        if nexts:
            st.markdown(f'<div class="section-h">➡️ {esc(u["next_up"])}</div>', unsafe_allow_html=True)
            cols = st.columns(len(nexts))
            for col, t in zip(cols, nexts):
                with col:
                    practise_button(t, f"next-{t}", grade=grade_now, kind="secondary", stretch=True)
    elif v["pending"]:
        p = v["pending"]
        with st.form(f"q-{len(ss.tr)}"):
            heading = next((m["text"].split("\n")[0] for m in reversed(ss.tr) if m["agent"] == "assessor"),
                           u["your_turn"])
            st.markdown(
                f'<div class="q-head"><span class="q-tag">✍️ {esc(u["your_turn"])}</span>'
                f'<span class="ask-sub">{esc(heading)}</span></div>',
                unsafe_allow_html=True,
            )
            show(p["text"])
            if p["generated"]:
                st.caption(u["generated"])
            choice = st.radio(
                u["choose"],
                range(len(p["options"])),
                format_func=lambda i: p["options"][i],
                index=None,
            )
            with st.expander(u["work"]):
                work = st.text_area(u["work"], max_chars=2000, label_visibility="collapsed")
            confidence_labels = {
                "en": {None: "Skip", "low": "Not sure", "medium": "Somewhat sure", "high": "Very sure"},
                "ur": {None: "چھوڑ دیں", "low": "یقین نہیں", "medium": "کچھ یقین ہے", "high": "پورا یقین ہے"},
            }[L]
            confidence = st.radio(
                u["sure"],
                [None, "low", "medium", "high"],
                format_func=lambda value: confidence_labels[value],
                horizontal=True,
            )
            submitted = st.form_submit_button(u["check"], type="primary")
            if submitted and choice is not None:
                with st.spinner(u["thinking"]):
                    step(answer=choice, work=work.strip() or None, confidence=confidence)
                st.rerun()

    if v["mode"] != "done":
        st.markdown(
            f'<div class="ask-head"><div class="ask-ico">💬</div><div>'
            f'<div class="ask-title">{esc(u["ask_title"])}</div>'
            f'<div class="ask-sub">{esc(u["ask_sub"])}</div></div></div>',
            unsafe_allow_html=True,
        )
        with st.form("ask-form", clear_on_submit=True):
            c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
            question = c1.text_input(u["ask_label"], placeholder=u["ask_ph"], max_chars=500)
            asked = c2.form_submit_button(u["ask_btn"], type="primary", width="stretch")
        if asked and question.strip():
            with st.spinner(u["thinking"]):
                step(question=question.strip())
            st.rerun()
    # Questions and answers live in their own scrolling box. Streamlit keeps a
    # fixed-height box of chat messages scrolled to the bottom, so the newest is last.
    turns = sorted(qa_turns)
    if turns or v["mode"] != "done":
        if turns:
            st.markdown(f'<div class="mini-h">💬 {esc(u["qa_title"])} ({len(turns)})</div>',
                        unsafe_allow_html=True)
        with st.container(height=440 if turns else 90, border=True, key="qa_box"):
            if not turns:
                st.markdown(f'<div class="empty">{esc(u["qa_empty"])}</div>', unsafe_allow_html=True)
            for n, turn in enumerate(turns):
                if n:
                    st.markdown('<div class="qa-sep"></div>', unsafe_allow_html=True)
                for m in ss.tr:
                    if m.get("turn") == turn:
                        message(m, L)

with side:
    st.markdown(
        f'<div class="panel"><div class="panel-h"><div class="panel-title">🗺️ {esc(u["plan"])}</div></div>'
        f"{plan_timeline(v, L)}</div>",
        unsafe_allow_html=True,
    )
    plan_download(ss.s, key="lesson-pdf")
    st.button(f"📋 {u['open_plan']}", width="stretch", on_click=_open_plan, args=(ss.lid,))
    if v.get("goal"):
        card(u["goal"], v["goal"], accent=True)
    if v.get("escalated"):
        card(u["notified"], u["notified_body"], accent=True)
    if v.get("prerequisite_gaps"):
        st.markdown(f'<div class="section-h">🔁 {esc(u["prereq"])}</div>', unsafe_allow_html=True)
        for gap in v["prerequisite_gaps"]:
            if gap.get("topic") in CUR["topics"]:
                practise_button(gap["topic"], f"gap-{gap['topic']}", grade=ss.s["grade"])

    st.markdown(f'<div class="section-h">📈 {esc(u["progress"])}</div>', unsafe_allow_html=True)
    if v["mastery"]:
        for topic_key, value in v["mastery"].items():
            st.markdown(status_html(topic_name(topic_key, L), value), unsafe_allow_html=True)
            if topic_key != current_topic and value < config.MASTERY_THRESHOLD:
                practise_button(topic_key, f"side-{topic_key}", label=f"{u['practise']} →",
                                grade=ss.s["grade"])
    else:
        st.markdown(f'<div class="empty">{esc(u["progress_empty"])}</div>', unsafe_allow_html=True)

    with st.expander(f"🤖 {u['activity']}"):
        st.caption("Recent agent messages (no learner text).")
        st.json(ss.s["log"][-12:])
