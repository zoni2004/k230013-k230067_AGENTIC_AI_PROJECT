import sqlite3

from fastapi.testclient import TestClient
import pytest

from taleemai import auth, config, graph, store
import api


def _client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "access-test.sqlite"))
    monkeypatch.setattr(config, "AUTH_JWT_SECRET", "test-secret-that-is-long-enough-for-jwt")
    monkeypatch.setattr(config, "AUTH_ACCESS_TOKEN_MINUTES", 15)
    monkeypatch.setattr(config, "AUTH_REGISTER_LIMIT", 20)
    monkeypatch.setattr(config, "AUTH_LOGIN_LIMIT", 20)
    monkeypatch.setattr(config, "AUTH_RATE_WINDOW_SECONDS", 60)
    monkeypatch.setattr(config, "API_REQUEST_LIMIT", 20)
    return TestClient(api.app)


def _register(client, username):
    response = client.post(
        "/auth/register",
        json={"username": username, "password": "correct horse battery"},
    )
    assert response.status_code == 201
    return response.json()["access_token"]


def test_passwords_are_salted_hashes_and_registration_cannot_choose_role(
    monkeypatch, tmp_path
):
    client = _client(monkeypatch, tmp_path)
    _register(client, "learner1")
    _register(client, "learner2")

    with sqlite3.connect(config.DB_PATH) as connection:
        rows = connection.execute(
            "SELECT password_hash, role FROM auth_users ORDER BY username"
        ).fetchall()
    assert rows[0][0] != "correct horse battery"
    assert rows[0][0] != rows[1][0]
    assert [row[1] for row in rows] == ["student", "student"]
    assert all(auth.verify_password("correct horse battery", row[0]) for row in rows)
    elevated = client.post(
        "/auth/register",
        json={
            "username": "try_admin",
            "password": "correct horse battery",
            "role": "admin",
        },
    )
    assert elevated.status_code == 422


def test_login_issues_jwt_and_invalid_credentials_are_rejected(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    token = _register(client, "login_student")

    login = client.post(
        "/auth/token",
        json={"username": "login_student", "password": "correct horse battery"},
    )
    assert login.status_code == 200
    me = client.get("/me", headers={"Authorization": f"Bearer {login.json()['access_token']}"})
    assert me.status_code == 200
    assert me.json()["role"] == "student"
    assert client.get("/me").status_code == 401
    invalid = client.post(
        "/auth/token",
        json={"username": "login_student", "password": "wrong password"},
    )
    assert invalid.status_code == 401
    assert store.verify_audit_chain()["valid"]
    assert token


def test_api_sessions_are_private_and_audit_entries_exclude_student_text(
    monkeypatch, tmp_path
):
    client = _client(monkeypatch, tmp_path)
    student_a = _register(client, "learner_a")
    student_b = _register(client, "learner_b")
    received = {}

    def fake_run(state, answer=None, question=None, work=None, confidence=None):
        received.update(
            answer=answer,
            question=question,
            work=work,
            confidence=confidence,
        )
        return {**state, "student_question": question}

    monkeypatch.setattr(
        graph,
        "run_turn",
        fake_run,
    )
    monkeypatch.setattr(graph, "view", lambda state: {"mode": state["mode"]})

    started = client.post(
        "/start",
        headers={"Authorization": f"Bearer {student_a}"},
        json={"topic": "photosynthesis", "language": "en"},
    )
    assert started.status_code == 200
    session_id = started.json()["session_id"]

    raw_student_text = "private learner sentence 93b71a"
    forbidden = client.post(
        "/turn",
        headers={"Authorization": f"Bearer {student_b}"},
        json={"session_id": session_id, "question": raw_student_text},
    )
    assert forbidden.status_code == 404

    accepted = client.post(
        "/turn",
        headers={"Authorization": f"Bearer {student_a}"},
        json={"session_id": session_id, "question": raw_student_text},
    )
    assert accepted.status_code == 200
    another_start = client.post(
        "/start",
        headers={"Authorization": f"Bearer {student_a}"},
        json={"topic": "photosynthesis", "language": "en"},
    )
    assert another_start.status_code == 200
    work_text = "2 + 3 = 5"
    work_turn = client.post(
        "/turn",
        headers={"Authorization": f"Bearer {student_a}"},
        json={
            "session_id": another_start.json()["session_id"],
            "answer": 0,
            "work": work_text,
            "confidence": "low",
        },
    )
    assert work_turn.status_code == 200
    assert received == {
        "answer": 0,
        "question": None,
        "work": work_text,
        "confidence": "low",
    }
    with sqlite3.connect(config.DB_PATH) as connection:
        audit_rows = connection.execute(
            "SELECT action, resource_type, resource_id, outcome, previous_hash, entry_hash "
            "FROM audit_log"
        ).fetchall()
    assert raw_student_text not in repr(audit_rows)
    assert work_text not in repr(audit_rows)
    assert all(len(row[5]) == 64 for row in audit_rows)
    assert store.verify_audit_chain()["valid"]


def test_staff_roles_can_verify_audit_but_cannot_start_student_sessions(
    monkeypatch, tmp_path
):
    client = _client(monkeypatch, tmp_path)
    teacher = auth.provision_staff("teacher1", "staff password at least", "teacher")
    teacher_token = auth.create_access_token(teacher)
    headers = {"Authorization": f"Bearer {teacher_token}"}

    denied = client.post(
        "/start",
        headers=headers,
        json={"topic": "photosynthesis", "language": "en"},
    )
    assert denied.status_code == 403
    verification = client.get("/audit/verify", headers=headers)
    assert verification.status_code == 200
    assert verification.json()["valid"] is True


def test_api_rate_limit_applies_per_user(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    token = _register(client, "limited_student")
    monkeypatch.setattr(config, "API_REQUEST_LIMIT", 1)
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"topic": "photosynthesis", "language": "en"}

    assert client.post("/start", headers=headers, json=payload).status_code == 200
    limited = client.post("/start", headers=headers, json=payload)
    assert limited.status_code == 429
    assert limited.headers["Retry-After"] == "60"


def test_audit_hash_chain_detects_record_tampering(monkeypatch, tmp_path):
    _client(monkeypatch, tmp_path)
    auth.register_student("audit_student", "another strong password")
    assert store.verify_audit_chain()["valid"]

    with sqlite3.connect(config.DB_PATH) as connection:
        connection.execute("UPDATE audit_log SET action='changed' WHERE id=1")

    assert store.verify_audit_chain()["valid"] is False


def test_streamlit_state_store_rejects_cross_account_access(monkeypatch, tmp_path):
    _client(monkeypatch, tmp_path)
    owner = auth.register_student("owner_user", "another strong password")
    other = auth.register_student("other_user", "another strong password")
    learner_text = "question must not appear in audit"
    store.save("lesson-session", {"question": learner_text}, owner["id"])

    assert store.load("lesson-session", owner["id"]) == {"question": learner_text}
    assert store.load("lesson-session", other["id"]) is None
    with pytest.raises(PermissionError):
        store.save("lesson-session", {"question": "changed"}, other["id"])
    with sqlite3.connect(config.DB_PATH) as connection:
        rows = connection.execute("SELECT * FROM audit_log").fetchall()
    assert learner_text not in repr(rows)
    assert store.verify_audit_chain()["valid"]


def test_existing_learner_table_migrates_and_legacy_rows_stay_unowned(
    monkeypatch, tmp_path
):
    database = tmp_path / "legacy.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE learners("
            "id TEXT PRIMARY KEY, state TEXT, updated TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        connection.execute(
            "INSERT INTO learners(id, state) VALUES('legacy-id', '{\"mode\":\"done\"}')"
        )
    monkeypatch.setattr(config, "DB_PATH", str(database))
    owner = auth.register_student("migrated_user", "another strong password")

    assert store.load("legacy-id", owner["id"]) is None
    store.save("new-id", {"mode": "learning"}, owner["id"])
    assert store.load("new-id", owner["id"]) == {"mode": "learning"}
