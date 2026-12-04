"""A2A-style structured messages and agent cards. NOTE: inspired by the A2A idea (typed, task-oriented
agent-to-agent messages); it is NOT an implementation of the official A2A protocol."""
import time

AGENT_CARDS = {
    "supervisor": "Routes the workflow using conditional logic over the shared learner state.",
    "planner": "Builds a prerequisite-ordered learning plan from diagnostic mastery.",
    "teacher": "Explains / hints / re-teaches using retrieved curriculum chunks with citations.",
    "assessor": "Serves diagnostic and practice questions (bank or LLM-generated, validated).",
    "diagnostician": "Analyzes answer patterns, written steps, confidence, and prerequisite gaps.",
    "evaluator": "Scores answers, tags misconceptions, updates BKT mastery, recommends next action.",
}


def msg(sender, receiver, kind, **payload):
    return {"from": sender, "to": receiver, "type": kind, "payload": payload, "ts": round(time.time(), 2)}
