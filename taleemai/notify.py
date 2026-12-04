"""Escalation delivery.

Every escalation is always written to the SQLite ``escalations`` table, which
the teacher dashboard reads (that queue is the primary delivery channel). If
``ESCALATION_WEBHOOK_URL`` is set, a metadata-only JSON notification is also
POSTed to it (e.g. a school's Slack/Teams/email-relay webhook). The payload
never contains learner text, usernames, or answers; staff open the dashboard
to see who needs help.
"""
import json
import logging
import os
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)


def webhook_url():
    return os.getenv("ESCALATION_WEBHOOK_URL", "").strip()


def _payload(record):
    return {
        "event": "taleemai.escalation",
        "id": record["id"],
        "kind": record["kind"],
        "topic": record.get("topic"),
        "categories": list(record.get("categories") or []),
        "severity": int(record.get("severity") or 0),
        "action": "Open the TaleemAI teacher dashboard to review this escalation.",
    }


def escalation_created(record, timeout=5):
    """Send a best-effort webhook; failures are logged, never raised to the learner."""
    url = webhook_url()
    if not url:
        return False
    if not url.startswith("https://"):
        logger.warning("ESCALATION_WEBHOOK_URL must use https; notification skipped")
        return False
    request = urllib.request.Request(
        url,
        data=json.dumps(_payload(record)).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("Escalation webhook failed: %s", exc)
        return False
