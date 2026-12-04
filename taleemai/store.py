"""SQLite persistence for accounts, owner-scoped learner state, and metadata-only audit events."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import sqlite3
import uuid

from . import config

_GENESIS_HASH = "0" * 64


class UserExistsError(ValueError):
    """Raised when an account username is already registered."""


@contextmanager
def _db():
    connection = sqlite3.connect(config.DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS learners("
        "id TEXT PRIMARY KEY, state TEXT, updated TEXT DEFAULT CURRENT_TIMESTAMP)"
    )
    columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(learners)")
    }
    if "owner_id" not in columns:
        connection.execute("ALTER TABLE learners ADD COLUMN owner_id TEXT")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS auth_users(
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL COLLATE NOCASE UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('student', 'teacher', 'admin')),
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS api_sessions(
            id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL REFERENCES auth_users(id),
            state TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS api_sessions_owner ON api_sessions(owner_id);
        CREATE TABLE IF NOT EXISTS rate_limit_buckets(
            bucket_key TEXT NOT NULL,
            window_start INTEGER NOT NULL,
            request_count INTEGER NOT NULL,
            PRIMARY KEY(bucket_key, window_start)
        );
        CREATE TABLE IF NOT EXISTS audit_log(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            actor_user_id TEXT,
            action TEXT NOT NULL,
            resource_type TEXT NOT NULL,
            resource_id TEXT,
            outcome TEXT NOT NULL,
            previous_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS escalations(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            kind TEXT NOT NULL CHECK(kind IN ('academic', 'safety')),
            seq INTEGER NOT NULL,
            topic TEXT,
            categories TEXT NOT NULL DEFAULT '[]',
            severity INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'open'
                CHECK(status IN ('open', 'acknowledged', 'resolved')),
            created_at TEXT NOT NULL,
            handled_by TEXT,
            handled_at TEXT,
            UNIQUE(session_id, kind, seq)
        );
        CREATE INDEX IF NOT EXISTS escalations_status ON escalations(status);
        CREATE TABLE IF NOT EXISTS study_assessments(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id TEXT NOT NULL,
            topic TEXT NOT NULL,
            kind TEXT NOT NULL CHECK(kind IN ('pre', 'post')),
            score INTEGER NOT NULL,
            total INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS usability_responses(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id TEXT NOT NULL,
            answers TEXT NOT NULL,
            sus_score REAL NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _append_audit(
    connection,
    actor_user_id,
    action,
    resource_type,
    resource_id=None,
    outcome="success",
):
    previous = connection.execute(
        "SELECT id, entry_hash FROM audit_log ORDER BY id DESC LIMIT 1"
    ).fetchone()
    entry_id = previous["id"] + 1 if previous else 1
    previous_hash = previous["entry_hash"] if previous else _GENESIS_HASH
    created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    event = {
        "id": entry_id,
        "created_at": created_at,
        "actor_user_id": actor_user_id,
        "action": action,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "outcome": outcome,
        "previous_hash": previous_hash,
    }
    canonical = json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    connection.execute(
        "INSERT INTO audit_log("
        "id, created_at, actor_user_id, action, resource_type, resource_id, "
        "outcome, previous_hash, entry_hash) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            entry_id,
            created_at,
            actor_user_id,
            action,
            resource_type,
            resource_id,
            outcome,
            previous_hash,
            entry_hash,
        ),
    )


def _hash_audit_row(row):
    event = {
        "id": row["id"],
        "created_at": row["created_at"],
        "actor_user_id": row["actor_user_id"],
        "action": row["action"],
        "resource_type": row["resource_type"],
        "resource_id": row["resource_id"],
        "outcome": row["outcome"],
        "previous_hash": row["previous_hash"],
    }
    canonical = json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def create_user(username, password_hash, role):
    if role not in {"student", "teacher", "admin"}:
        raise ValueError("invalid account role")
    user_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    with _db() as connection:
        try:
            connection.execute(
                "INSERT INTO auth_users(id, username, password_hash, role, created_at) "
                "VALUES(?, ?, ?, ?, ?)",
                (user_id, username, password_hash, role, created_at),
            )
        except sqlite3.IntegrityError as exc:
            if "UNIQUE constraint failed: auth_users.username" in str(exc):
                raise UserExistsError("username is already registered") from exc
            raise
        _append_audit(
            connection,
            user_id,
            f"user.created.{role}",
            "user",
            user_id,
        )
    user = get_user_by_id(user_id)
    if user is None:
        raise RuntimeError("created account could not be loaded")
    return user


def _user_dict(row, include_password_hash=False):
    if row is None:
        return None
    user = {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "active": bool(row["active"]),
    }
    if include_password_hash:
        user["password_hash"] = row["password_hash"]
    return user


def get_auth_user(username):
    with _db() as connection:
        row = connection.execute(
            "SELECT id, username, password_hash, role, active "
            "FROM auth_users WHERE username=? COLLATE NOCASE",
            (username,),
        ).fetchone()
    return _user_dict(row, include_password_hash=True)


def get_user_by_id(user_id):
    with _db() as connection:
        row = connection.execute(
            "SELECT id, username, role, active FROM auth_users WHERE id=?",
            (user_id,),
        ).fetchone()
    return _user_dict(row)


def log_event(actor_user_id, action, resource_type, resource_id=None, outcome="success"):
    with _db() as connection:
        _append_audit(
            connection, actor_user_id, action, resource_type, resource_id, outcome
        )


def verify_audit_chain():
    with _db() as connection:
        rows = connection.execute(
            "SELECT id, created_at, actor_user_id, action, resource_type, resource_id, "
            "outcome, previous_hash, entry_hash FROM audit_log ORDER BY id"
        ).fetchall()
    previous_hash = _GENESIS_HASH
    for row in rows:
        if row["previous_hash"] != previous_hash:
            return {"valid": False, "entries_checked": row["id"] - 1}
        calculated_hash = _hash_audit_row(row)
        if not hmac.compare_digest(calculated_hash, row["entry_hash"]):
            return {"valid": False, "entries_checked": row["id"] - 1}
        previous_hash = row["entry_hash"]
    return {"valid": True, "entries_checked": len(rows)}


def consume_rate_limit(bucket_key, limit, window_seconds, now=None):
    if limit < 1 or window_seconds < 1:
        raise ValueError("rate-limit settings must be positive")
    current_time = int(datetime.now(timezone.utc).timestamp() if now is None else now)
    window_start = current_time - current_time % window_seconds
    with _db() as connection:
        connection.execute(
            "DELETE FROM rate_limit_buckets WHERE window_start < ?",
            (window_start - 86400,),
        )
        cursor = connection.execute(
            "INSERT INTO rate_limit_buckets(bucket_key, window_start, request_count) "
            "VALUES(?, ?, 1) ON CONFLICT(bucket_key, window_start) DO UPDATE SET "
            "request_count=request_count+1 "
            "WHERE rate_limit_buckets.request_count < ?",
            (bucket_key, window_start, limit),
        )
    return cursor.rowcount == 1


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def save(lid, state, owner_id):
    serialized = json.dumps(state, ensure_ascii=False)
    with _db() as connection:
        cursor = connection.execute(
            "INSERT INTO learners(id, state, owner_id, updated) VALUES(?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET state=excluded.state, "
            "updated=excluded.updated WHERE learners.owner_id=excluded.owner_id",
            (lid, serialized, owner_id, _now()),
        )
        if cursor.rowcount != 1:
            raise PermissionError("learner state is owned by another account")
        _append_audit(connection, owner_id, "learner.state.saved", "learner", lid)


def load(lid, owner_id):
    with _db() as connection:
        row = connection.execute(
            "SELECT state FROM learners WHERE id=? AND owner_id=?",
            (lid, owner_id),
        ).fetchone()
    return json.loads(row["state"]) if row else None


def create_api_session(session_id, owner_id, state):
    serialized = json.dumps(state, ensure_ascii=False)
    updated_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    with _db() as connection:
        connection.execute(
            "INSERT INTO api_sessions(id, owner_id, state, updated_at) VALUES(?, ?, ?, ?)",
            (session_id, owner_id, serialized, updated_at),
        )
        _append_audit(connection, owner_id, "session.started", "session", session_id)


def load_api_session(session_id, owner_id):
    with _db() as connection:
        row = connection.execute(
            "SELECT state FROM api_sessions WHERE id=? AND owner_id=?",
            (session_id, owner_id),
        ).fetchone()
    return json.loads(row["state"]) if row else None


def save_api_session(session_id, owner_id, state):
    serialized = json.dumps(state, ensure_ascii=False)
    updated_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    with _db() as connection:
        cursor = connection.execute(
            "UPDATE api_sessions SET state=?, updated_at=? WHERE id=? AND owner_id=?",
            (serialized, updated_at, session_id, owner_id),
        )
        if cursor.rowcount != 1:
            return False
        _append_audit(connection, owner_id, "session.turn", "session", session_id)
    return True


def list_lessons(owner_id, limit=50):
    """The owner's saved lessons, newest first: [{"id", "updated", "state"}]."""
    with _db() as connection:
        rows = connection.execute(
            "SELECT id, updated, state FROM learners WHERE owner_id=? ORDER BY updated DESC LIMIT ?",
            (owner_id, int(limit)),
        ).fetchall()
    lessons = []
    for row in rows:
        try:
            state = json.loads(row["state"])
        except (TypeError, json.JSONDecodeError):
            continue
        lessons.append({"id": row["id"], "updated": _sort_key(row["updated"]), "state": state})
    return lessons


# ---------------------------------------------------------------- learner profiles
def _sort_key(timestamp):
    """Normalise SQLite CURRENT_TIMESTAMP and ISO timestamps for ordering."""
    return str(timestamp or "").replace(" ", "T")[:26]


def _session_rows(connection, owner_id=None):
    """Yield (owner_id, updated, state) for every saved UI and API session."""
    rows = []
    for table, column in (("learners", "updated"), ("api_sessions", "updated_at")):
        query = f"SELECT owner_id, {column} AS updated, state FROM {table}"
        params = ()
        if owner_id is not None:
            query += " WHERE owner_id=?"
            params = (owner_id,)
        for row in connection.execute(query, params):
            if row["owner_id"] is None:
                continue
            try:
                state = json.loads(row["state"])
            except (TypeError, json.JSONDecodeError):
                continue
            rows.append((row["owner_id"], _sort_key(row["updated"]), state))
    rows.sort(key=lambda item: item[1])
    return rows


def _merge_profile(states):
    mastery, misconceptions, topics_studied = {}, {}, set()
    for state in states:
        topics_studied.add(state.get("topic"))
        for topic, value in (state.get("mastery") or {}).items():
            mastery[topic] = value  # later sessions overwrite earlier estimates
        for item in state.get("misconceptions") or []:
            if not isinstance(item, dict) or not item.get("tag"):
                continue
            key = (item.get("topic"), item["tag"])
            misconceptions[key] = misconceptions.get(key, 0) + 1
    return {
        "mastery": mastery,
        "misconceptions": [
            {"topic": topic, "tag": tag, "count": count}
            for (topic, tag), count in sorted(misconceptions.items(), key=lambda kv: -kv[1])
        ],
        "sessions": len(states),
        "topics_studied": sorted(t for t in topics_studied if t),
    }


def load_profile(owner_id):
    """Persistent learner model aggregated from all of the owner's saved sessions."""
    with _db() as connection:
        states = [state for _, _, state in _session_rows(connection, owner_id)]
    return _merge_profile(states)


# ---------------------------------------------------------------- escalations
def _escalation_items(state):
    """Text-free escalation records implied by a session state."""
    items = []
    seq = 0
    for message in state.get("log") or []:
        payload = message.get("payload") or {}
        if message.get("type") == "decision" and payload.get("decision") == "escalate":
            items.append(("academic", seq, payload.get("topic"), [], 0))
            seq += 1
    for index, event in enumerate(state.get("safety_escalations") or []):
        items.append((
            "safety", index, state.get("current"),
            list(event.get("categories") or []), int(event.get("severity") or 0),
        ))
    return items


def record_escalations(owner_id, session_id, state):
    """Persist new escalations for teacher review; returns newly created records."""
    created = []
    with _db() as connection:
        for kind, seq, topic, categories, severity in _escalation_items(state):
            cursor = connection.execute(
                "INSERT OR IGNORE INTO escalations(owner_id, session_id, kind, seq, topic, "
                "categories, severity, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                (owner_id, session_id, kind, seq, topic,
                 json.dumps(categories), severity, _now()),
            )
            if cursor.rowcount == 1:
                record = {
                    "id": cursor.lastrowid, "kind": kind, "topic": topic,
                    "categories": categories, "severity": severity,
                }
                created.append(record)
                _append_audit(
                    connection, owner_id, f"escalation.created.{kind}",
                    "escalation", str(cursor.lastrowid),
                )
    if created:
        from . import notify

        for record in created:
            notify.escalation_created(record)
    return created


def list_escalations(status=None):
    query = (
        "SELECT e.id, e.kind, e.topic, e.categories, e.severity, e.status, e.created_at, "
        "e.handled_at, u.username AS student, h.username AS handled_by "
        "FROM escalations e LEFT JOIN auth_users u ON u.id = e.owner_id "
        "LEFT JOIN auth_users h ON h.id = e.handled_by"
    )
    params = ()
    if status:
        query += " WHERE e.status=?"
        params = (status,)
    query += " ORDER BY e.severity DESC, e.created_at DESC"
    with _db() as connection:
        rows = connection.execute(query, params).fetchall()
    return [
        {**dict(row), "categories": json.loads(row["categories"] or "[]")}
        for row in rows
    ]


def update_escalation(escalation_id, new_status, staff_user_id):
    if new_status not in {"acknowledged", "resolved"}:
        raise ValueError("status must be acknowledged or resolved")
    with _db() as connection:
        cursor = connection.execute(
            "UPDATE escalations SET status=?, handled_by=?, handled_at=? WHERE id=?",
            (new_status, staff_user_id, _now(), int(escalation_id)),
        )
        if cursor.rowcount != 1:
            return False
        _append_audit(
            connection, staff_user_id, f"escalation.{new_status}",
            "escalation", str(escalation_id),
        )
    return True


# ---------------------------------------------------------------- teacher overview
def class_summary():
    """Aggregate, text-free class view: per-topic mastery and misconception counts."""
    with _db() as connection:
        students = {
            row["id"] for row in connection.execute(
                "SELECT id FROM auth_users WHERE role='student'"
            )
        }
        rows = [r for r in _session_rows(connection) if r[0] in students]
    by_owner = {}
    for owner_id, _, state in rows:
        by_owner.setdefault(owner_id, []).append(state)
    topics, misconceptions = {}, {}
    for states in by_owner.values():
        profile = _merge_profile(states)
        for topic, value in profile["mastery"].items():
            topics.setdefault(topic, []).append(float(value))
        for item in profile["misconceptions"]:
            key = (item["topic"], item["tag"])
            entry = misconceptions.setdefault(key, {"count": 0, "learners": 0})
            entry["count"] += item["count"]
            entry["learners"] += 1
    return {
        "learners": len(by_owner),
        "topics": [
            {
                "topic": topic,
                "learners": len(values),
                "mean_mastery": round(sum(values) / len(values), 3),
                "mastered": sum(v >= config.MASTERY_THRESHOLD for v in values),
            }
            for topic, values in sorted(topics.items())
        ],
        "misconceptions": [
            {"topic": topic, "tag": tag, **counts}
            for (topic, tag), counts in sorted(
                misconceptions.items(), key=lambda kv: -kv[1]["count"]
            )
        ],
    }


# ---------------------------------------------------------------- evaluation study
def record_assessment(owner_id, topic, kind, score, total):
    if kind not in {"pre", "post"}:
        raise ValueError("kind must be pre or post")
    if not 0 <= int(score) <= int(total) or int(total) < 1:
        raise ValueError("invalid score")
    with _db() as connection:
        connection.execute(
            "INSERT INTO study_assessments(owner_id, topic, kind, score, total, created_at) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (owner_id, topic, kind, int(score), int(total), _now()),
        )
        _append_audit(connection, owner_id, f"study.{kind}_test", "topic", topic)


def assessments_for(owner_id, topic):
    with _db() as connection:
        rows = connection.execute(
            "SELECT kind, score, total, created_at FROM study_assessments "
            "WHERE owner_id=? AND topic=? ORDER BY created_at",
            (owner_id, topic),
        ).fetchall()
    return [dict(row) for row in rows]


def record_usability(owner_id, answers, sus_score):
    with _db() as connection:
        connection.execute(
            "INSERT INTO usability_responses(owner_id, answers, sus_score, created_at) "
            "VALUES(?, ?, ?, ?)",
            (owner_id, json.dumps(list(answers)), float(sus_score), _now()),
        )
        _append_audit(connection, owner_id, "study.usability", "survey")


def study_data():
    """Raw, pseudonymous study records for analysis (owner IDs, no usernames)."""
    with _db() as connection:
        assessments = [dict(r) for r in connection.execute(
            "SELECT owner_id, topic, kind, score, total, created_at "
            "FROM study_assessments ORDER BY created_at"
        )]
        usability = [dict(r) for r in connection.execute(
            "SELECT owner_id, answers, sus_score, created_at FROM usability_responses"
        )]
    for row in usability:
        row["answers"] = json.loads(row["answers"])
    return {"assessments": assessments, "usability": usability}
