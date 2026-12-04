"""Offline evaluation harness: simulated learners run through the real LangGraph workflow.
Reports workflow completion, routing behaviour and grounding (CLO-3: evaluate performance)."""
import os
import random

# Always offline and deterministic: ignore any LLM key in the shell or .env.
os.environ["TALEEMAI_SKIP_DOTENV"] = "1"
os.environ["GEMINI_API_KEY"] = ""
os.environ["OPENROUTER_API_KEY"] = ""

from taleemai.graph import init_state, run_turn  # noqa: E402
from taleemai.tools import CUR  # noqa: E402

SUBJ = {t: v["subject"] for t, v in CUR["topics"].items()}


def right(q): return next(i for i, o in enumerate(q["options"]) if o["ok"])
def wrong(q): return next(i for i, o in enumerate(q["options"]) if not o["ok"])


POLICIES = {
    "strong":  lambda q, i: right(q),
    "weak":    lambda q, i: wrong(q),
    "mixed":   lambda q, i: wrong(q) if i % 3 == 0 else right(q),
    "weak_in_target": lambda q, i: right(q) if q["topic"] == "integers" else wrong(q),
}


def simulate(topic, policy, lang="en", max_turns=40):
    s = run_turn(init_state(CUR["topics"][topic]["grade"], SUBJ[topic], topic, lang))
    for i in range(max_turns):
        if s["mode"] == "done" or not s.get("pending"):
            break
        s = run_turn(s, answer=policy(s["pending"], i))
    return s


def decisions(s):
    return [m["payload"]["decision"] for m in s["log"] if m["type"] == "decision"]


if __name__ == "__main__":
    random.seed(7)
    print(f"{'topic':15} {'policy':15} {'finished':9} {'escalated':10} {'turns':6} {'grounded':9} decisions")
    for topic in CUR["topics"]:
        for name, pol in POLICIES.items():
            s = simulate(topic, pol)
            ds = decisions(s)
            lessons = [m for m in s["log"] if m["type"] == "lesson"]
            grounded = all(m["payload"]["sources"] for m in lessons) if lessons else True
            print(f"{topic:15} {name:15} {str(s['mode']=='done'):9} {str(s['escalated']):10} {len(ds):<6} {str(grounded):9} {','.join(dict.fromkeys(ds))}")
