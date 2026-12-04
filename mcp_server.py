"""Exposes selected TaleemAI tools over the Model Context Protocol (MCP).  Run:  python mcp_server.py
Inspect:  npx @modelcontextprotocol/inspector python mcp_server.py"""
from mcp.server.fastmcp import FastMCP
from taleemai import tools
from taleemai.tools import CUR, tx

mcp = FastMCP("taleemai-tools")


@mcp.tool()
def retrieve_lesson(query: str, topic: str | None = None, subject: str | None = None, k: int = 2) -> list[dict]:
    """Retrieve curriculum chunks (with source metadata) relevant to a query."""
    return [{k_: h[k_] for k_ in ("id", "topic", "text_en", "text_ur", "source", "score")}
            for h in tools.retrieve_lesson(query, topic, subject, k)]


@mcp.tool()
def get_practice_question(topic: str, language: str = "en") -> dict:
    """Return a practice question (no answer key) for a topic."""
    q = tools.get_question(topic)
    return tools.render_question(q, language if language in ("en", "ur") else "en")


@mcp.tool()
def check_answer(question_id: str, option_text: str, language: str = "en") -> dict:
    """Check an answer by its option text and return correctness, misconception tag and explanation."""
    q = next((x for x in CUR["questions"] if x["id"] == question_id), None)
    if not q:
        return {"error": "unknown question_id"}
    for o in q["options"]:
        if tx(o["t"], language) == option_text:
            return {"correct": o["ok"], "misconception": o.get("m"), "explanation": tx(q["explain"], language)}
    return {"error": "option not found"}


if __name__ == "__main__":
    mcp.run()
