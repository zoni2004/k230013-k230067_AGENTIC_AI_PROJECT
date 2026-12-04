# TaleemAI: 15-minute presentation outline

About 12 slides and 1–1.5 minutes each, with a 4-minute live demo. Speaker notes are in italics.

1. **Title.** TaleemAI: Agentic-AI personalized learning for Pakistani students. Names, IDs, AI4015.
2. **Problem.** Access is unequal and individual support is scarce [1]–[3]. *Content alone does
   not show whether a student has understood.*
3. **Goal and scope.** Grades 6–10 Maths and Science, Urdu/English, a supplementary tool and not
   a teacher replacement. List the exclusions.
4. **Architecture.** Supervisor plus five agents and the shared LearnerState (Table I).
   *Point out the typed messages and per-agent tool allow-lists.*
5. **The adaptive loop.** Diagnose → plan → teach → practise → diagnose → decide. Show the
   routing rules as a flowchart: hint / prerequisite / re-teach / advance / escalate.
6. **Learner model.** BKT update, guess/low-confidence handling, misconception taxonomy and
   SymPy step checks, and the persistent profile across sessions.
7. **Grounded bilingual RAG.** Hybrid dense+BM25, grounding thresholds, mandatory citations, and
   "not sure, ask your teacher" when evidence is missing.
8. **Live demo (4 min).** Log in as a student, set a goal, take the pre-test, then run the lesson:
   answer wrong to trigger a hint and a prerequisite review, then answer right to see mastery
   rise. Switch to the teacher account to show the escalation queue and class misconceptions.
   *Have a backup screen recording ready.*
9. **Safety and ethics.** PII redaction, distress detection that stops the flow, a text-free
   escalation queue and webhook, an audit hash chain, and aggregate-only data for teachers.
10. **Evaluation.** 79 tests passing; 52/52 simulated runs complete and grounded; retrieval
    P=0.88/R=1.00 on the held-out set; safety recall 1.00 on synthetic data; bias audit clean.
    Add learner-study numbers here, or state that none were collected.
11. **Limitations.** Content written by the team (no licensed textbooks yet), small item bank,
    default BKT parameters, no real-learner study, placeholder crisis contacts.
12. **Future work and Q&A.** Licensed curriculum, classroom pilot with consent, BKT fitting,
    offline mode.
