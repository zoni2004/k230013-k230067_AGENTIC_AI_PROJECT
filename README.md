# TaleemAI: Agentic AI-Powered Personalized Learning Platform (AI4015 Course Project)

Prototype for Pakistani students (Grades 6-10, Mathematics & Science, Urdu/English). It diagnoses what a learner knows,
plans a prerequisite-ordered path, teaches from retrieved curriculum notes with citations, generates practice,
tags misconceptions, updates a mastery estimate, and decides the next step.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py          # UI
pytest -q                     # tests
python evaluate.py            # simulated-learner evaluation table
uvicorn api:app --reload      # optional REST backend
python mcp_server.py          # optional MCP tool server
python scripts/evaluate_bias.py   # content bias / language-parity audit
python scripts/study_report.py    # pre/post-test gains and SUS usability results
docker compose up --build     # deploy UI (:8501) + API (:8000) with a persistent volume
```
Offline mode uses the stored curriculum notes and question bank. LLM-written
explanations and generated questions need either an `OPENROUTER_API_KEY` (model set by
`OPENROUTER_MODEL`, default `anthropic/claude-haiku-5.5`; any model id from openrouter.ai/models works) or a `GEMINI_API_KEY`. Put the key in
a local `.env` (copy `.env.example`; it is git-ignored). The app and API read `.env` on
start. `evaluate.py` always runs offline.

From a fresh copy (no `data/chroma/` index yet), put the chapter PDFs in `data/sources/` and
build the index once with `python scripts/ingest.py --manifest data/sources.csv --rebuild`.
Without PDFs the app still runs and teaches from the stored notes.

## Project files
| Path | Purpose |
|---|---|
| `app.py` | Streamlit app (student lesson pages and teacher dashboard) |
| `taleemai/` | Agents, LangGraph workflow, retrieval, learner model, safety, storage, plan PDF |
| `taleemai/ingest/` | PDF extraction, chunking, tagging, embeddings, vector store |
| `data/curriculum.json` | Lesson notes and question bank (English and Urdu) |
| `data/sources.csv`, `data/sources/` | Textbook chapter list (with `status` active/hidden) and the PDFs |
| `data/resources.json` | Study links and preparation tips per topic |
| `data/crisis_contacts.json` | Support contacts shown on safety alerts (placeholders) |
| `data/retrieval_thresholds.json` | Calibrated grounding thresholds |
| `data/retrieval_tune.json`, `retrieval_eval.json`, `safety_eval.json` | Evaluation sets |
| `data/review_queue.csv`, `data/teacher_review.xlsx` | Ingestion review queue and teacher review sheet |
| `api.py`, `mcp_server.py` | Optional REST backend and MCP tool server |
| `evaluate.py`, `scripts/` | Evaluation, ingestion, calibration, review and account scripts |
| `tests/` | 108 pytest tests |
| `Dockerfile`, `docker-compose.yml` | Optional container deployment |
| `docs/` | Report draft and presentation outline |

Generated at run time and safe to delete: `taleemai.db` (accounts and saved lessons; deleting
it resets them), `data/chroma/` (rebuild with `scripts/ingest.py`), `__pycache__/`,
`.pytest_cache/`. Never share `.env`: it holds your API key.

## Current results
Run on 2026-12-05 with the commands above (offline):
- `pytest -q`: 108 passed.
- `python evaluate.py`: 52/52 simulated-learner runs completed, all with citations; strong
  learners never escalated, always-wrong learners always escalated (average turns 2.8 strong,
  8.9 weak, 8.1 mixed, 9.3 weak-in-target).
- `python scripts/evaluate_retrieval_holdout.py`: held-out precision 0.867, recall 0.867
  (21 queries, 15 answerable).
- `python scripts/evaluate_safety.py`: 166 synthetic examples, self-harm recall 1.000, benign
  false-positive rate 0.000.
- `python scripts/evaluate_bias.py`: 65 items, all gates pass.
- Topic check on practice questions: 37/39 bank questions accepted, 14/216 cross-topic
  pairings wrongly accepted.

On Windows, set `PYTHONIOENCODING=utf-8` before running `evaluate_bias.py` so the console can
print its symbols.

## Learner features
- **Grade, subject, topic, language, and learning goal.** The pickers sit in a bar at the
  top of the lesson page (navigation, a dark/light switch and *Sign out* are in the top bar).
  Only grade, subject and topic combinations backed by an ingested textbook chapter are
  offered (`taleemai/catalog.py`, built from `data/sources.csv`); see *Which options appear*.
  The optional goal (max 200 characters) is PII-redacted and safety-screened, shown in the
  learning plan, and passed to the tutor prompt as untrusted text. It is not used as a
  retrieval query, so it cannot weaken grounding.
- **Ask the tutor.** Questions typed under the lesson are answered by the LLM, citing the
  course notes when they are relevant. An answer with no valid citation is labelled
  "General answer, not from your course notes". Homework-style requests still need an
  attempt first, and every answer passes the output safety filter. Offline, ungrounded
  questions get "not sure, ask your teacher". Each answer uses one LLM call from the
  `LLM_MAX_CALLS_PER_SESSION` budget.
  Questions and answers appear under the ask box in their own scrolling panel, newest at
  the bottom.
- **Learning plans.** The lesson's side panel shows the plan as a timeline with a
  *Download plan (PDF)* button (English or Urdu, `taleemai/plan_pdf.py`; disabled while
  the diagnostic runs). The *My plans* page lists every saved lesson (newest first, from
  `store.list_lessons`). For each step it shows how to prepare (prerequisites to review,
  the textbook chapter for the learner's grade, topic tips, what to bring), the TaleemAI
  lesson notes, and study links (`taleemai/resources.py`, `data/resources.json`: a checked
  Wikipedia article plus Khan Academy, BBC Bitesize and YouTube searches). Unfinished lessons
  can be continued from there. The PDF contains the same guide with clickable links.
- **Practise links.** Every place that names a topic to work on (My progress, suggested next
  topics, ideas to revisit, prerequisites, the lesson's progress list, the finish screen and
  plan steps) has a *Practise →* button that starts a lesson on it at the learner's grade.
- **Persistent learner profile.** Mastery estimates and misconception counts are aggregated
  from all of a learner's saved sessions (`store.load_profile`). A new lesson seeds its BKT
  priors from the profile unless "Continue from my saved progress" is unticked. The
  *My progress* page shows the profile and suggests the weakest topic next.
- **Pre-/post-test and usability survey.** The *Pre-/post-test* page gives a no-feedback test
  on the topic and its prerequisite; the first attempt is recorded as `pre`, later ones as
  `post`. Questions marked `"holdout": true` in `curriculum.json` are used only for tests and
  never for practice. Without holdout items the test reuses bank items, so gains partly
  reflect familiarity; say so in the report. The *Feedback survey* page runs the 10-item
  System Usability Scale (English/Urdu).

## Teacher dashboard and escalation delivery
Teacher/admin accounts get a dashboard with four tabs:
- **Escalations:** every academic escalation (stuck after repeated re-teaching) and every
  safety escalation (severity ≥ 2) is written to the `escalations` table, with the
  student's username, topic, categories and severity only, never the learner's words. Staff
  can acknowledge and resolve items; each action is audit-logged. If
  `ESCALATION_WEBHOOK_URL` (HTTPS) is set, a metadata-only JSON notice is also POSTed to it
  (e.g. a school Slack/Teams/email relay). The learner sees a "Teacher notified" card.
- **Class overview:** mean mastery per topic and the most common misconceptions, aggregated
  across students.
- **Study results:** paired pre/post gains, normalised gain and mean SUS.
- **Audit:** hash-chain verification.

The same data is available from the REST API: `GET /teacher/escalations`,
`POST /teacher/escalations/{id}`, `GET /teacher/summary`, `GET /teacher/study`, plus
`GET /profile`, `GET /study/test/{topic}`, `POST /study/test` and `POST /study/usability`
for students. `POST /start` accepts `goal` and `use_profile`.

## Deployment
`docker compose up --build` builds one image and runs the Streamlit UI on port 8501 and the
FastAPI backend on port 8000. SQLite and the Hugging Face model cache live in the
`taleemai-state` volume. Put `OPENROUTER_API_KEY` (or `GEMINI_API_KEY`), `AUTH_JWT_SECRET`, and optionally
`ESCALATION_WEBHOOK_URL` in a local `.env` (never commit it). To use Streamlit Community
Cloud instead, point it at `app.py` and set the same values as app secrets. The free tier
resets local files, so learner data there is not durable.

## Accounts, access control, and audit
The Streamlit app and REST API require an account. Public registration creates
student accounts only. Passwords are stored as salted scrypt hashes. API
sessions use signed HS256 JWTs; set a unique `AUTH_JWT_SECRET` of at least 32
bytes before using the REST API. Never commit the secret. For example, generate
one with `python -c "import secrets; print(secrets.token_urlsafe(48))"` and set
it in the API process environment. Tokens expire after
`AUTH_ACCESS_TOKEN_MINUTES`.

Create teacher or administrator accounts only from a trusted local terminal:
`python -m scripts.create_user teacher-name --role teacher` or
`python -m scripts.create_user admin-name --role admin`. The command prompts
for the password without placing it in shell history. Students can start and
continue only their own sessions. Teachers and administrators cannot read individual
session transcripts; they see escalation metadata, class-level aggregates, and audit
integrity.

Registration and login are rate limited per client IP for the REST API and per
username in the Streamlit app; tutoring API requests are limited per account.
Defaults and windows can be adjusted with the `AUTH_*` and `API_REQUEST_LIMIT`
settings in `.env.example`. The SQLite audit log is a SHA-256 hash chain with
account/session metadata only: it does not contain request bodies, learner
questions, answers, or passwords. It can detect changes within the retained
chain, but a database administrator able to rewrite the entire database can
also recompute the chain; export/anchor it externally for stronger tamper
evidence. Session state itself is stored separately in SQLite and is not
encrypted at rest by this prototype.

## Safety limitations
Safety checks are layered heuristics with an optional LLM classifier, not
clinical-grade assessment and not a substitute for a trained safeguarding
professional. They can miss risk or flag benign language. The current app
records text-free safety categories in the learner state and queues an escalation on the
teacher dashboard (and the optional webhook). It does not contact emergency services, and
nobody is alerted unless a teacher monitors the dashboard or the webhook. Do not use this
prototype with learners until a teacher or institution replaces every
placeholder in `data/crisis_contacts.json` with verified local contacts and
approves the safety and consent procedures. Do not add real learner details to
the safety evaluation set.

Run `python scripts/evaluate_safety.py` to print per-category precision and
recall. The build gate requires at least 0.95 recall for labelled immediate
self-harm examples and at most 0.03 false positives on benign examples; passing
this small synthetic set does not establish real-world safety.

### LLM requests and privacy
LLM requests (OpenRouter or Gemini) time out after `LLM_REQUEST_TIMEOUT_SECONDS` and retry rate
limits or server errors up to `LLM_MAX_RETRIES`. SQLite caches generated
responses using a hash of the prompt and request settings; prompts themselves
are not stored. Calls are limited by `LLM_MAX_CALLS_PER_SESSION` and
`LLM_DAILY_BUDGET` (UTC day). Set `LLM_CACHE_ENABLED=0` to disable response
caching. Generated practice questions are schema-checked, and simple arithmetic
answers are recomputed before use; unavailable or rejected generations fall
back to the stored question bank.

### Approved-source ingestion
PDF sources are listed in `data/sources.csv`; each row must have a `license` and an
`approved_by` value (ingestion refuses rows without them). The current rows state that the
chapters are personal copies used only for a private local demo. Run
`python scripts/ingest.py --manifest data/sources.csv --rebuild` to extract and
index them together with both language variants of the curriculum lessons.
Pages without extractable text are reported for OCR, and uncertain topic
assignments are written to `data/review_queue.csv`. Fill its `assigned_topic` column with a
topic ID from `curriculum.json` (e.g. `linear_eq`), or `exclude` to drop the passage, then
re-run with `--rebuild`. Decisions are kept in the queue and reapplied on later runs; an
unknown topic ID stops ingestion before anything is indexed. A tagged PDF passage takes its
topic's curriculum grade and subject, because lesson retrieval filters on them. The book's own
labels are kept as `source_grade` and `source_subject`.

Put source PDFs in `data/sources/`, with one row per PDF in `data/sources.csv` (`file` is
relative to `data/`, e.g. `sources/math7_ch3.pdf`). Split books into chapters that match
curriculum topics. If a PDF covers one topic, put its topic ID in the optional `topic`
column: every passage is then tagged with it (`topic_match = manifest`). Passage-level
auto-tagging scatters a single chapter across unrelated topics, so prefer this. Rows
without a `topic` are auto-tagged, and uncertain passages go to the review queue, which can
still exclude or re-assign any passage. Use the book's real grade and subject.

After the index changes substantially, recalibrate the grounding thresholds on the tuning
split and re-check the held-out split:
`python scripts/calibrate_retrieval.py` then `python scripts/evaluate_retrieval_holdout.py`.

### Teacher review of curriculum content
`python scripts/export_review_sheet.py` writes `data/teacher_review.xlsx`: one row per topic
name, lesson note, question, option, hint and explanation, with English and Urdu side by
side, an answer-key column, and yes/no dropdowns. The teacher fills the yellow columns
(`content_ok`, `urdu_ok`, `corrected_english`, `corrected_urdu`, `comments`, `reviewer`).
Then run `python scripts/apply_review_sheet.py data/teacher_review.xlsx --dry-run` to
preview, and run it again without `--dry-run` to write `curriculum.json` (a timestamped
backup is made first). Items become `teacher_reviewed` when every row is approved or
corrected, and `needs_revision` when a row is marked wrong without a fix. Rows whose
text changed after export are reported as conflicts and skipped. The answer key is never
changed automatically. Re-run `python scripts/ingest.py --rebuild` afterwards. The default persistent
backend is ChromaDB; set `INGEST_VECTOR_BACKEND=faiss` to use FAISS. The
multilingual E5 model is configured by `INGEST_EMBEDDING_MODEL` and may need to
be downloaded once before the first ingestion run.

### Retrieval calibration
Tune thresholds only with `python scripts/calibrate_retrieval.py`, which reads
`data/retrieval_tune.json`. The separate 21-query `data/retrieval_eval.json`
is held out and not used by calibration; report its precision and recall with
`python scripts/evaluate_retrieval_holdout.py`. The previous 49-query set was
already used during development and is now explicitly the tuning split, not an
independent test. Any score from it is therefore training-set performance.
Dense defaults remain provisional until a populated vector index is evaluated.
Environment values in `.env.example` override `data/retrieval_thresholds.json`.

## Diagnostic response analysis
Each submitted answer passes through the diagnostician before mastery is
updated. A fixed misconception taxonomy is checked against curriculum labels;
the analyzer then checks bounded written steps with a safe arithmetic parser and
SymPy equivalence/error models. It distinguishes an arithmetic slip from a
repeated misconception, records low-confidence or explicitly guessed answers
without treating them as mastery evidence, and records unmet direct
prerequisites. A constrained LLM classifier is used only when written work
remains unclassified after deterministic analysis. Written work is optional,
PII-redacted, limited to 2,000 characters, and cleared from the active graph
state after analysis. The LLM is not called for already-classified response
patterns.

## Architecture
```
Student → Supervisor ─┬→ Planner      (prereq-ordered plan from diagnostic)
          (LangGraph  ├→ Teacher      (RAG: explain / hint / re-teach / prereq review / doubts, with citations)
           conditional├→ Assessor     (diagnostic + practice questions; LLM-generated ones are schema-validated)
           routing)   ├→ Diagnostician (fixed taxonomy, written-step analysis, guess/slip/stability signals)
                      └→ Evaluator    (BKT mastery update and next-action decision)
```
Next-action policy (evaluator → supervisor): mastery ≥ 0.85 → **advance/complete**; correct but not mastered → **more practice**;
1st wrong → **hint**; 2nd wrong → **revisit prerequisite**, else **re-teach**; still stuck after 2 re-teaches → **escalate to teacher**.

| Proposal item | Where |
|---|---|
| Supervisor + 5 workers, shared state | `taleemai/agents.py`, `graph.py` |
| Learner model (mastery, attempts, misconceptions) | state + `tools.update_mastery` (Bayesian Knowledge Tracing, a 2-state HMM) |
| Hybrid retrieval and grounded uncertainty | `taleemai/rag.py` (ChromaDB/FAISS + multilingual E5 and BM25; stricter TF-IDF fallback) |
| Bilingual Urdu/English | `data/curriculum.json`, UI RTL rendering |
| MCP tool server | `mcp_server.py` (3 tools; no broader protocol-compliance claim) |
| A2A-style structured messages | `messages.py` (inspired by A2A; **not** protocol-compliant, as the proposal says we must not claim) |
| Safety, privacy, human oversight | `guardrails.py` (PII redaction, distress escalation), tool allow-lists, uncertainty message, teacher escalation, pseudonymous storage |
| FastAPI / Streamlit / SQLite | `api.py`, `app.py`, `store.py` |
| Evaluation (functional, grounding, workflow) | `tests/`, `evaluate.py` |
| Learning goal, grade selection (§7.2 step 1) | `graph.init_state(goal=...)`, `app.py` setup bar, `catalog.py` |
| Persistent learner profile | `store.load_profile`, `init_state(profile=...)` |
| Teacher escalation and dashboard (§9, Obj. 8) | `store.record_escalations`, `notify.py`, `app.py` staff view |
| Pre/post test, usability (Obj. 7) | `study.py`, `scripts/study_report.py` |
| Bias and inclusion checks (§12) | `scripts/evaluate_bias.py` |
| Deployment (Phase 7) | `Dockerfile`, `docker-compose.yml` |

## Mapping to AI4015 outline
| Week | Topic | In this project |
|---|---|---|
| 1-2 | Agentic AI, agent components, architectures | Supervisor-worker architecture, shared state |
| 9, 10 | Evaluation metrics, RAG | `rag.py`, grounding checks, `evaluate.py` |
| 12 | MCP (host/client/server) | `mcp_server.py` |
| 13 | A2A | `messages.py` (typed agent messages + agent cards) |
| 14 | LangGraph / frameworks | `graph.py` |
| 15 | Tool use / function calling | `tools.py` with per-agent allow-lists |
| 16 | Trust, safety, ethics, governance | `guardrails.py`, escalation, citation, privacy |

CLOs: CLO-1 techniques (agents, RAG, MCP) · CLO-2 optimisation/probabilistic modelling (BKT; parameter fitting is a natural extension) ·
CLO-3 evaluation (`evaluate.py`, usability session) · CLO-4 current applications (education).

### Which options appear
`taleemai/catalog.py` offers a grade/subject/topic combination only if a manifest row for it
has `status` `active` (blank also counts) and its PDF exists. Rows marked `hidden` stay in
the index but are never offered or cited; `status_note` says why. Currently hidden: the two
Grade 10 Mathematics chapters (Unit 8 is "Application of Trigonometry", not the introductory
topic, and OCR garbles most formulas in both). Grade 9 Mathematics has no source, and
Newton's laws has none, so they do not appear. Physics chapters count as Science.

A lesson cites only the textbook chapter for its own grade (`catalog.titles_for`); a
prerequisite with no chapter at that grade uses the nearest lower grade. Free-form questions
may use any chapter at or below the learner's grade. Textbook chunks that are mostly OCR
noise (under 30% word-like tokens) are not quoted or used as context. Without any PDFs
(fresh checkout) every topic is offered and taught from the stored notes.

Generated practice questions are written from the topic's own lesson note plus at most one
readable passage from the learner's grade, and must pass `agents._on_topic`: retrieving
lesson notes with the question and its answer must rank the topic in the top two. On the 39
bank questions this accepts 37 and accepts a question as a different topic in 14 of 216
pairings; a rejected question falls back to the bank. Diagnostic questions on a
prerequisite are labelled as such.

## Limitations (state these honestly in the report)
- `data/curriculum.json` holds **original teaching notes written for this project**: 13 topics,
  26 bilingual lessons, and 39 questions (3 per topic). Have a teacher review the notes and
  Urdu translations. `data/sources.csv` lists 17 English textbook chapters (National Book
  Foundation, Grades 6–10) covering 12 of the 13 topics; `newton` has no textbook source. These
  are OCR'd scans: prose extracts cleanly, but formulas are often garbled (e.g. `x² = 4`
  read as `x? = 4`, `°` lost), so quoted excerpts can contain noise. No Urdu-medium textbook
  is indexed. Citation page numbers are pages within each chapter PDF, not book pages.
- BKT parameters (slip/guess/learn) are default values, not fitted to real learner data.
- Dense retrieval requires an ingested index and a locally available embedding model; otherwise retrieval uses the lexical fallback. The shipped curriculum is demo content, and retrieval evaluation is small.
- Tested with the real `langgraph` package. Tests use simulated learners. No learner study has
  been run: pre/post tests and the SUS survey are implemented, but they need institutional
  approval and guardian consent before use with minors.
- `data/crisis_contacts.json` still contains placeholders that a school must replace with
  verified contacts.
- The bias audit is a word-list heuristic over the curriculum, not an evaluation of LLM output.
- Study links are a short hand-checked list (Wikipedia) plus search links; the search results
  themselves are not reviewed. Preparation tips need teacher review like the notes.
- General (uncited) answers to student questions come from the LLM's own knowledge; they are
  safety-filtered and labelled, but not checked against the curriculum.

## Course deliverables checklist
6-page IEEE report (draft: `docs/report_draft.md`) · 15-minute presentation (outline: `docs/presentation_outline.md`) · working demo · AI-usage declaration (proposal §14) · team contributions (K230013, K230067).
