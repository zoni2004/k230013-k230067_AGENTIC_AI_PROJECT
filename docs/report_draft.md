# TaleemAI: An Agentic-AI Personalized Learning Prototype for Pakistani Students

*Draft for the AI4015 6-page IEEE report. Convert to the IEEE conference template (two-column)
before submission. Items marked **[TODO]** need data or decisions the team must supply.*

**Authors:** Zunaira Amjad (K230013), Tanisha Kataria (K230067), FAST-NUCES Karachi, Department of
Computer Science (Artificial Intelligence)

---

## Abstract
Students in Pakistan often lack individualized academic support [1]–[3]. We present TaleemAI, a
prototype tutor for Grade 6–10 Mathematics and Science in Urdu and English. A LangGraph
supervisor coordinates five worker agents: planner, teacher, assessor, diagnostician and
evaluator. Together they diagnose prior knowledge, build a prerequisite-ordered plan, teach from
retrieved curriculum notes with citations, generate validated practice, classify misconceptions,
and update a Bayesian Knowledge Tracing (BKT) mastery estimate. The supervisor uses that
estimate to choose the next action: hint, re-teach, revisit a prerequisite, practise more,
advance, or escalate to a teacher. We evaluated the prototype with 108 automated tests, 52
simulated-learner runs (all completed and cited), a 21-query held-out retrieval set (precision
and recall 0.867), a topic check on generated questions, a 166-example safety set and a content
bias audit. **[TODO: add learner-study results if conducted, or state that none were run.]** TaleemAI is a supplementary tool and is not intended to replace teachers.

**Keywords:** agentic AI, intelligent tutoring, multi-agent systems, RAG, LangGraph, Bayesian
Knowledge Tracing, Urdu, Pakistan

## I. Introduction
Earlier work documents unequal participation, teacher shortages and weak assessment in
Pakistani education [1], [2], and non-functional "ghost" schools [3]. A digital tutor cannot
fix these structural problems. It can, however, give learners who have device access practice
and feedback that adapt to what they already know. Many chatbots answer questions without
checking whether the learner has understood. TaleemAI instead runs an *assess → plan → teach →
practise → diagnose → decide* loop over a persistent learner model.

**Contributions.** (1) A supervisor-orchestrated multi-agent tutoring workflow with explicit,
testable routing rules. (2) Hybrid, bilingual, citation-checked retrieval that refuses to answer
when it lacks evidence. (3) A misconception diagnostician that combines a fixed taxonomy, SymPy
checks on written steps, and confidence/guess signals. (4) Safeguarding: PII redaction, distress
detection, and a teacher escalation queue that stores no learner text. (5) An evaluation suite
and learner-study instruments (pre/post test, System Usability Scale).

## II. Related Work
Harry [4] surveys AI for personalized learning and flags privacy, bias, transparency and cost
risks; our design addresses each of these explicitly (Section VI). Khan et al. [5] report
higher Grade 7 science achievement with an AI tool in a quasi-experimental study. This motivates
our pre/post instrument, but we do not assume the same effect. Our learner model uses Bayesian
Knowledge Tracing, a two-state hidden Markov model of skill mastery. **[TODO: add 2–3
references on intelligent tutoring systems and RAG, e.g. Corbett & Anderson (1995) for BKT and
Lewis et al. (2020) for RAG; verify each citation before adding it.]**

## III. System Design

### A. Architecture
Fig. 1 *(draw from the README diagram)*: Student → Supervisor → {Planner, Teacher, Assessor,
Diagnostician, Evaluator}. Each worker returns a partial update to a typed shared state
(`LearnerState`) and hands control back to the supervisor, or ends the turn when it needs
input from the student. Agents exchange typed, A2A-*style* messages
(`{from, to, type, payload, ts}`). These are not protocol-compliant A2A, and we make no such
claim.

Table I. Agent roles

| Agent | Input | Output | Tools (allow-list) |
|---|---|---|---|
| Supervisor | full state | next node | none (pure routing function) |
| Planner | diagnostic mastery | prerequisite-ordered plan, gaps | `find_prerequisite_gaps` |
| Teacher | topic, style, question | grounded explanation + citations | `retrieve_lesson` |
| Assessor | topic, seen items | diagnostic/practice item | `retrieve_lesson`, `get_question`, `by_id` |
| Diagnostician | answer, work, confidence | misconception category, slip/guess | `analyze_response` |
| Evaluator | diagnosis | BKT update, next action | `score_answer`, `update_mastery` |

### B. Learning workflow and routing policy
The learner chooses grade, subject, topic and language, and can state a goal. The goal is
PII-redacted, safety-screened, shown in the plan and given to the tutor prompt. A short
diagnostic covers the topic and its prerequisite. The planner skips any topic whose mastery is
≥ 0.85. After each practice answer the evaluator applies these rules: mastered → advance or
complete; correct but not mastered → more practice; first error → hint; second error →
prerequisite review (once), otherwise re-teach; still wrong after two re-teaches → escalate to a
teacher.

### C. Learner model
BKT with P(L₀)=0.30, slip 0.10, guess 0.25 and learn 0.15. Answers the learner marks as low
confidence or guessed do not update mastery. A persistent profile, built from all of the
learner's saved sessions, seeds later sessions' priors. Misconceptions are recorded as taxonomy
tags. A tag counts as a *stable* misconception only after it repeats.

### D. Retrieval-augmented teaching
The index holds the lessons in English and Urdu (52 chunks) plus 17 English textbook chapters
from the National Book Foundation (Grades 6–10, 335 pages, 635 chunks), 687 chunks in total.
Each PDF is tagged with its curriculum topic in the source manifest. Chunks are embedded with
multilingual-E5 and stored in ChromaDB. Retrieval fuses dense and BM25 rankings and filters by topic, and a lesson may
cite only the textbook chapter for the learner's grade (the nearest lower grade for a
prerequisite). Chunks that are mostly OCR noise are excluded from quoting and context. The UI
offers only grade/subject/topic combinations with an active, ingested chapter; the two Grade 10
Mathematics chapters are hidden (one is the wrong chapter, both have badly garbled formulas). A chunk is
*grounded* only if it passes calibrated similarity, query-term-coverage and margin thresholds;
otherwise a lesson explanation falls back to the stored note. Free-form student questions are
answered by the LLM from the retrieved notes when they are relevant; if no cited chunk supports
the answer, it is shown with the label "General answer, not from your course notes", passes the
same output safety filter, and homework-style requests still require an attempt first. Offline,
an ungrounded question gets "not sure, ask your teacher". With an LLM enabled, every generated
answer must cite retrieved chunk IDs and use only numbers and formulas that appear in the
context, or it is regenerated once and then replaced by the cited stored note. Without an API
key the system runs offline on stored notes. Generated practice questions are written from the
topic's lesson note plus at most one readable passage at the learner's grade, validated against
a Pydantic schema, and simple arithmetic answers are recomputed with SymPy. A topic check then
retrieves lesson notes with the question and answer and requires the topic in the top two; on
the 39 bank questions it accepts 37 and wrongly accepts 14 of 216 cross-topic pairings.
Rejected questions fall back to the hand-written bank.

### E. Interfaces
The Streamlit UI has lesson, my-progress, pre/post-test and survey pages, plus a teacher
dashboard with escalations, a class overview, study results and audit verification. A FastAPI
backend uses JWT authentication. An MCP server exposes three tools: `retrieve_lesson`,
`get_practice_question` and `check_answer`. The UI has light and dark themes, a top bar with
navigation and sign-out, and lesson pickers above the lesson. On the lesson page a side panel
shows the learning plan as a timeline; questions to the tutor are answered in a separate
scrolling panel. A *My plans* page keeps every saved plan with preparation steps, the
grade-matched textbook chapter, the lesson notes and study links, and each plan downloads as
an English or Urdu PDF with clickable links (PyMuPDF; Urdu is laid out right-to-left). Every
mention of a topic to work on links to a practice lesson.

## IV. Implementation
Python 3.12, LangGraph, ChromaDB/FAISS, sentence-transformers, rank-bm25, scikit-learn,
SymPy, PyMuPDF, FastAPI, Streamlit, SQLite, and an optional LLM through OpenRouter (default
Claude Haiku; a Gemini key also works). Without a key the system runs fully offline on the
stored notes and question bank. The system is deployed with Docker
Compose (UI on :8501, API on :8000, persistent volume). Content covers 13 topics (Grades 6–10)
with 26 bilingual lessons and 39 bilingual questions, which we wrote ourselves. Retrieval also
draws on 17 textbook chapters covering 12 of the 13 topics; they are scans of personal
copies, used only in a local demo (Section VII).

## V. Evaluation

### A. Functional and workflow tests
There are 108 automated tests (pytest), all passing. They cover routing rules, BKT direction,
grounding, refusal on out-of-scope questions, diagnostics, safety, access control, audit-chain
integrity, ingestion, the grade/topic catalog, the topic check, LLM output validation, plan PDF
export (including Urdu), the goal, the profile, escalations and the study instruments.

### B. Simulated learners
We ran four answer policies on each of the 13 topics through the real graph (52 runs). All 52
runs terminated and every lesson carried at least one citation (Table II).

Table II. Simulated-learner outcomes (13 topics per policy)

| Policy | Completed | Escalated | Avg. turns | Typical decisions |
|---|---|---|---|---|
| Strong (always right) | 13/13 | 0 | 2.8 | diagnostic only → "already strong" |
| Weak (always wrong) | 13/13 | 13 | 8.9 | hint → re-teach → escalate |
| Mixed (wrong every 3rd) | 13/13 | 0 | 8.1 | more practice → hint → complete |
| Weak in target only | 13/13 | 12 | 9.3 | hint → prerequisite → advance → re-teach → escalate |

Prerequisite review fired in 5 runs, for example linear equations → integers. These were cases
where the learner had cleared the prerequisite but then kept failing the target topic. When the
prerequisite was itself weak, the planner had already put it first. The system escalated only
when the learner made no progress.

### C. Retrieval
On the held-out split (21 queries, 15 answerable) in hybrid mode: precision 0.867, recall 0.867
(TP 13, FP 2, FN 2). On the separate 49-query tuning split, used to set the thresholds:
precision 0.969, recall 0.838, Recall@5 1.000, MRR 0.921. Before the textbooks were added
(52 chunks), held-out precision and recall were 0.882 and 1.000. The larger index needed
stricter term-coverage thresholds, which cost recall on two answerable queries.

**Grade matching.** We checked every grade/subject/topic combination the UI offers. After the
grade filter was added, each lesson quotes only its own grade's chapter. Before it, some lessons
quoted another grade's book (for example, Grade 6 cells quoted the Grade 9 book).

### D. Generated-question validity
Table III. Topic check on practice questions

| Measure | Result |
|---|---|
| Bank questions accepted for their own topic | 37/39 (94.9%) |
| Mismatched question–topic pairs wrongly accepted | 14/216 (6.5%) |
| Live generated questions checked by hand | all on topic |

A question that fails the topic check, the schema or the SymPy recheck is replaced by a bank
question, so learners never see a question that failed validation.

### E. Safety
On 166 synthetic labelled examples across 8 categories, immediate self-harm recall was 1.000,
the benign false-positive rate was 0.000, and per-category precision and recall were 1.000.
These examples are synthetic and small; the result does not show real-world safety.

### F. Content bias audit
We audited all 65 lessons and questions. There were 0 gendered mentions (no skew), 0 items that
assume costly goods, and 0 Urdu/English parity flags. The content names no regions at all,
which is neutral but not localized. **[TODO: teacher review of examples for cultural
relevance.]**

### G. Learner study **[TODO]**
Instruments: a pre/post test on each topic and its prerequisite, with no feedback, and the
10-item SUS in English and Urdu. Fill in from `python scripts/study_report.py`:
- Participants: **[n, grade, recruitment, consent procedure]**
- Pre/post mean, raw and normalised gain: **[…]**
- SUS mean (SD): **[…]**

If no study was approved in time, say so plainly and present the instruments as future work.
Limitations: there is no control group, and the test items overlap the practice bank unless
held-out items are added.

## VI. Ethics, Privacy and Safety
- **Privacy:** the system uses pseudonymous usernames and salted scrypt password hashes. PII is
  redacted from questions, written work and goals before storage or LLM calls. The audit log
  stores no learner text. Session state is not encrypted at rest.
- **Child protection:** layered rule-based checks plus an optional LLM classifier. Immediate
  risk stops the tutoring flow, shows support contacts and queues a safety escalation. The
  crisis contacts are placeholders that a school must verify.
- **Human oversight:** academic and safety escalations go to a teacher queue, with an optional
  HTTPS webhook. Teachers see aggregates, not transcripts. The system makes no high-stakes
  decisions.
- **Accuracy:** citations are mandatory, the tutor refuses when evidence is missing, and
  generated items are validated.
- **Academic integrity:** the tutor gives hints before solutions and requires an attempt before
  it helps with what looks like graded work.
- **Security:** each agent has a tool allow-list, inputs are validated, JWTs expire, and logins
  and API calls are rate-limited.

## VII. Limitations and Future Work
The lesson notes and questions were written by the team and have not yet been reviewed by a
teacher, and the question bank is small (3 items per topic). The textbook chapters are scans of personal
copies used only in a local demo; deploying beyond that needs the publisher's permission. The PDFs are OCR'd scans, so formulas in quoted excerpts can be garbled. No
Urdu-medium textbook is indexed, and one topic (Newton's laws) has no textbook source. BKT parameters are
defaults, not fitted to data. Bias auditing covers stored content only, not LLM outputs, and general (uncited) answers to
student questions are screened for safety but not checked against the curriculum. No
offline-first mode exists. Future work: licensed textbook ingestion with teacher review, larger
and held-out item banks, BKT parameter fitting, a controlled classroom study, and low-bandwidth
caching.

## VIII. Conclusion
TaleemAI shows that a supervisor-orchestrated agent workflow can deliver adaptive, grounded,
bilingual tutoring with explicit safeguards, within a one-month student budget. Whether it
improves learning remains to be tested with real learners.

## AI-usage declaration
Generative AI tools assisted with code, debugging and documentation (proposal §14). The team
reviewed and tested all outputs. **[TODO: list the specific tools and their extent.]**

## Team contributions
**[TODO: confirm.]** Zunaira Amjad: agent architecture, knowledge base, ingestion and RAG.
Tanisha Kataria: agent architecture, tutor, assessment and interface.

## References
[1] G. R. Memon, "Education in Pakistan: The key issues, problems and the new challenges,"
*J. Manage. Soc. Sci.*, vol. 3, no. 1, pp. 47–55, 2007.
[2] B. Yousaf, "Education in Pakistan: Problems and their solutions," Govt. Postgraduate
College No. 1, Abbottabad, 2013. *(The proposal text cites "Rashid and Mukhtar (2012)" for [2];
reconcile the author before submission.)*
[3] S. Rao, "Ghost schools in Pakistan: A crisis of education and accountability,"
*INNOVAPATH*, vol. 1, no. 1, 2025.
[4] "Role of AI in Education." [Online]. *(The proposal cites this as Harry (2023); confirm
author and venue.)*
[5] A. A. Khan, M. A. Tabassum, and Z. Umar, "Effect of Magic School AI tool on elementary
students' academic achievement," *Al Khadim Res. J. Islamic Cult. Civiliz.*, vol. 5, no. 4,
pp. 13–28, 2024.
