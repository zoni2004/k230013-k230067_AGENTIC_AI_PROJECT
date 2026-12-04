"""Authenticated FastAPI backend. Run with ``uvicorn api:app``."""
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from taleemai import auth, config, graph, store, study
from taleemai.tools import CUR, tx

app = FastAPI(title="TaleemAI API")
bearer = HTTPBearer(auto_error=False)


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Register(APIModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(min_length=12, max_length=1024)

    @field_validator("password")
    @classmethod
    def limit_password_bytes(cls, password):
        if len(password.encode("utf-8")) > 1024:
            raise ValueError("password is too long")
        return password


class TokenRequest(Register):
    pass


class Start(APIModel):
    topic: str = Field(min_length=1, max_length=100)
    language: str = Field(default="en", min_length=2, max_length=2)
    goal: str | None = Field(default=None, max_length=graph.GOAL_MAX_CHARS)
    use_profile: bool = True


class ExamAnswer(APIModel):
    question_id: str = Field(min_length=1, max_length=64)
    option_text: str | None = Field(default=None, max_length=500)


class ExamSubmission(APIModel):
    topic: str = Field(min_length=1, max_length=100)
    kind: Literal["pre", "post"]
    language: Literal["en", "ur"] = "en"
    answers: list[ExamAnswer] = Field(min_length=1, max_length=50)


class Usability(APIModel):
    answers: list[int] = Field(min_length=10, max_length=10)


class EscalationUpdate(APIModel):
    status: Literal["acknowledged", "resolved"]


class Turn(APIModel):
    session_id: str = Field(min_length=16, max_length=64)
    answer: int | None = Field(default=None, ge=0, le=3)
    question: str | None = Field(default=None, max_length=2000)
    work: str | None = Field(default=None, max_length=2000)
    confidence: Literal["low", "medium", "high"] | None = None

    @model_validator(mode="after")
    def validate_submission(self):
        if self.answer is not None and self.question is not None:
            raise ValueError("an answer and a separate question must be submitted separately")
        if self.work is not None and self.answer is None:
            raise ValueError("written work must accompany an answer")
        if self.work is not None and self.question is not None:
            raise ValueError("written work and a separate question must be submitted separately")
        if self.confidence is not None and self.answer is None:
            raise ValueError("confidence must accompany an answer")
        if self.answer is None and self.question is None:
            raise ValueError("turn must include an answer or a question")
        return self


def _client_identity(request):
    return request.client.host if request.client else "unknown"


def _enforce_limit(scope, identity, limit):
    key = auth.rate_bucket_key(scope, identity)
    if not store.consume_rate_limit(key, limit, config.AUTH_RATE_WINDOW_SECONDS):
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many requests; try again later",
            headers={"Retry-After": str(config.AUTH_RATE_WINDOW_SECONDS)},
        )


def _token_response(user):
    try:
        token = auth.create_access_token(user)
    except RuntimeError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "JWT authentication is not configured",
        ) from exc
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": config.AUTH_ACCESS_TOKEN_MINUTES * 60,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "role": user["role"],
        },
    }


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
):
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        claims = auth.decode_access_token(credentials.credentials)
    except auth.InvalidAccessToken as exc:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    user = store.get_user_by_id(claims["sub"])
    if (
        user is None
        or not user["active"]
        or claims.get("role") != user["role"]
    ):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_roles(*allowed_roles):
    def dependency(user=Depends(current_user)):
        if user["role"] not in allowed_roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient role")
        return user

    return dependency


@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
def register(r: Register, request: Request):
    try:
        auth.ensure_jwt_ready()
    except RuntimeError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "JWT authentication is not configured",
        ) from exc
    identity = _client_identity(request)
    _enforce_limit("register-ip", identity, config.AUTH_REGISTER_LIMIT)
    normalized = auth.normalize_username(r.username)
    _enforce_limit("register-name", normalized, config.AUTH_REGISTER_LIMIT)
    try:
        user = auth.register_student(normalized, r.password)
    except store.UserExistsError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "Username is unavailable") from exc
    return _token_response(user)


@app.post("/auth/token")
def login(r: TokenRequest, request: Request):
    try:
        auth.ensure_jwt_ready()
    except RuntimeError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "JWT authentication is not configured",
        ) from exc
    normalized = auth.normalize_username(r.username)
    identity = _client_identity(request)
    _enforce_limit("login-ip", identity, config.AUTH_LOGIN_LIMIT)
    _enforce_limit("login-name", normalized, config.AUTH_LOGIN_LIMIT)
    user = auth.authenticate(normalized, r.password)
    if user is None:
        store.log_event(None, "auth.login_failed", "authentication", outcome="failure")
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    store.log_event(user["id"], "auth.login_succeeded", "authentication", user["id"])
    return _token_response(user)


@app.get("/me")
def me(user=Depends(current_user)):
    return {"id": user["id"], "username": user["username"], "role": user["role"]}


@app.post("/start")
def start(r: Start, user=Depends(require_roles("student"))):
    _enforce_limit("api-user", user["id"], config.API_REQUEST_LIMIT)
    if r.topic not in CUR["topics"] or r.language not in ("en", "ur"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Unknown topic or language")
    topic = CUR["topics"][r.topic]
    session_id = uuid.uuid4().hex
    profile = store.load_profile(user["id"]) if r.use_profile else None
    state = graph.run_turn(
        graph.init_state(
            topic["grade"], topic["subject"], r.topic, r.language,
            goal=r.goal, profile=profile,
        )
    )
    store.create_api_session(session_id, user["id"], state)
    store.record_escalations(user["id"], session_id, state)
    return {"session_id": session_id, **graph.view(state)}


@app.post("/turn")
def turn(r: Turn, user=Depends(require_roles("student"))):
    _enforce_limit("api-user", user["id"], config.API_REQUEST_LIMIT)
    state = store.load_api_session(r.session_id, user["id"])
    if state is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown session")
    updated = graph.run_turn(
        state,
        answer=r.answer,
        question=r.question,
        work=r.work,
        confidence=r.confidence,
    )
    if not store.save_api_session(r.session_id, user["id"], updated):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown session")
    store.record_escalations(user["id"], r.session_id, updated)
    return graph.view(updated)


@app.get("/profile")
def profile(user=Depends(require_roles("student"))):
    """The learner's own persistent profile (mastery and misconception counts)."""
    return store.load_profile(user["id"])


@app.get("/study/test/{topic}")
def study_test(topic: str, language: Literal["en", "ur"] = "en",
               user=Depends(require_roles("student"))):
    """Pre/post test items without answer keys."""
    if topic not in CUR["topics"]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown topic")
    questions = study.exam_questions(topic)
    return {
        "topic": topic,
        "questions": [
            {"id": q["id"], "text": tx(q["q"], language),
             "options": [tx(o["t"], language) for o in q["options"]]}
            for q in questions
        ],
    }


@app.post("/study/test")
def submit_study_test(r: ExamSubmission, user=Depends(require_roles("student"))):
    _enforce_limit("api-user", user["id"], config.API_REQUEST_LIMIT)
    if r.topic not in CUR["topics"]:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Unknown topic")
    expected = {q["id"]: q for q in study.exam_questions(r.topic)}
    given = {a.question_id: a.option_text for a in r.answers}
    if set(given) != set(expected):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Answer every test question once")
    score = sum(
        any(o["ok"] and tx(o["t"], r.language) == given[qid] for o in q["options"])
        for qid, q in expected.items()
    )
    store.record_assessment(user["id"], r.topic, r.kind, score, len(expected))
    return {"topic": r.topic, "kind": r.kind, "score": score, "total": len(expected)}


@app.post("/study/usability")
def submit_usability(r: Usability, user=Depends(require_roles("student"))):
    try:
        score = study.sus_score(r.answers)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    store.record_usability(user["id"], r.answers, score)
    return {"sus_score": score}


@app.get("/teacher/escalations")
def teacher_escalations(
    status_filter: Literal["open", "acknowledged", "resolved"] | None = None,
    user=Depends(require_roles("teacher", "admin")),
):
    store.log_event(user["id"], "escalations.viewed", "escalation")
    return store.list_escalations(status_filter)


@app.post("/teacher/escalations/{escalation_id}")
def teacher_update_escalation(
    escalation_id: int, r: EscalationUpdate,
    user=Depends(require_roles("teacher", "admin")),
):
    if not store.update_escalation(escalation_id, r.status, user["id"]):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown escalation")
    return {"id": escalation_id, "status": r.status}


@app.get("/teacher/summary")
def teacher_summary(user=Depends(require_roles("teacher", "admin"))):
    """Aggregate class view; contains no learner text or usernames."""
    return store.class_summary()


@app.get("/teacher/study")
def teacher_study(user=Depends(require_roles("teacher", "admin"))):
    return study.summarize(store.study_data())


@app.get(
    "/audit/verify",
    dependencies=[Depends(require_roles("teacher", "admin"))],
)
def verify_audit():
    return store.verify_audit_chain()
