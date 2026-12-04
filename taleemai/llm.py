"""Budgeted, cached LLM client (Gemini or OpenRouter) with deterministic offline fallbacks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import random
import sqlite3
from contextlib import contextmanager
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generator

from . import config

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Base error for explicit LLM request failures."""


class LLMUnavailable(LLMError):
    """Raised when a configured Gemini client cannot be used."""


class LLMBudgetExceeded(LLMError):
    """Raised when session or global request limits have been reached."""


class LLMRequestError(LLMError):
    """Raised when a request fails after the allowed retries."""


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterHTTPError(Exception):
    """HTTP or API error from OpenRouter; ``status_code`` drives the retry policy."""

    def __init__(self, status_code: int | None, message: str):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


class OpenRouterClient:
    """Minimal OpenRouter chat-completions client using only the standard library."""

    def __init__(self, api_key: str, timeout_ms: int, opener: Callable = urllib.request.urlopen):
        self.api_key = api_key
        self.timeout_seconds = timeout_ms / 1000
        self._opener = opener

    def complete(self, model: str, prompt: str, system: str | None, schema: Any) -> str:
        if schema is not None:
            system = (f"{system}\n\n" if system else "") + (
                "Reply with only a JSON object that matches this JSON Schema, with no "
                "other text:\n" + json.dumps(schema, ensure_ascii=False)
            )
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.3}
        if schema is not None:
            body["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-Title": "TaleemAI",
            },
        )
        try:
            with self._opener(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise OpenRouterHTTPError(exc.code, detail) from None
        if isinstance(data, dict) and data.get("error"):
            error = data["error"]
            code = error.get("code") if isinstance(error, dict) else None
            message = error.get("message", "") if isinstance(error, dict) else str(error)
            raise OpenRouterHTTPError(code if isinstance(code, int) else None, message)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise OpenRouterHTTPError(None, "response had no message content") from None
        return content if isinstance(content, str) else ""


class LLMClient:
    """LLM client with request retries, SQLite caching, and call budgets."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        retry_base_seconds: float | None = None,
        max_calls_per_session: int | None = None,
        daily_budget: int | None = None,
        db_path: str | Path | None = None,
        cache_enabled: bool | None = None,
        client: Any = None,
        client_factory: Callable[[str, int], Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        provider: str | None = None,
    ):
        self.provider = (provider or config.LLM_PROVIDER).strip().lower()
        if self.provider == "openrouter":
            default_key, default_model = config.OPENROUTER_API_KEY, config.OPENROUTER_MODEL
        else:
            self.provider = "gemini"
            default_key, default_model = config.GEMINI_API_KEY, config.GEMINI_MODEL
        self.api_key = default_key if api_key is None else api_key
        self.model = model or default_model
        self.timeout_ms = int(
            (timeout_seconds or config.LLM_REQUEST_TIMEOUT_SECONDS) * 1000
        )
        self.max_retries = (
            config.LLM_MAX_RETRIES if max_retries is None else max_retries
        )
        self.retry_base_seconds = (
            config.LLM_RETRY_BASE_SECONDS
            if retry_base_seconds is None else retry_base_seconds
        )
        self.max_calls_per_session = (
            config.LLM_MAX_CALLS_PER_SESSION
            if max_calls_per_session is None else max_calls_per_session
        )
        self.daily_budget = config.LLM_DAILY_BUDGET if daily_budget is None else daily_budget
        self.db_path = Path(config.DB_PATH if db_path is None else db_path)
        self.cache_enabled = (
            config.LLM_CACHE_ENABLED if cache_enabled is None else cache_enabled
        )
        self._client = client
        self._client_factory = client_factory
        self._sleep = sleep
        self._schema_ready = False

    def available(self) -> bool:
        """Return whether a key (and, for Gemini, its SDK) is available."""
        if not self.api_key:
            return False
        if self._client is not None or self.provider == "openrouter":
            return True
        try:
            return importlib.util.find_spec("google.genai") is not None
        except (ImportError, ModuleNotFoundError):
            return False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        if not self._schema_ready:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    response TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS llm_session_usage (
                    usage_day TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    calls INTEGER NOT NULL,
                    PRIMARY KEY (usage_day, session_id)
                );
                CREATE TABLE IF NOT EXISTS llm_daily_usage (
                    usage_day TEXT PRIMARY KEY,
                    calls INTEGER NOT NULL
                );
                """
            )
            self._schema_ready = True
        return connection

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    @staticmethod
    def _schema_key(schema: Any) -> Any:
        if schema is None:
            return None
        if hasattr(schema, "model_json_schema"):
            return schema.model_json_schema()
        return schema

    def _cache_key(self, prompt: str, system: str | None, schema: Any) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "system": system or "",
                "schema": self._schema_key(schema),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read_cache(self, cache_key: str) -> str | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT response FROM llm_cache WHERE cache_key=?", (cache_key,)
            ).fetchone()
        return row[0] if row else None

    def _write_cache(self, cache_key: str, response: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO llm_cache(cache_key,response) VALUES(?,?)",
                (cache_key, response),
            )
            connection.commit()

    def _reserve_call(self, session_id: str) -> None:
        day = self._today()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            session = connection.execute(
                "SELECT calls FROM llm_session_usage WHERE usage_day=? AND session_id=?",
                (day, session_id),
            ).fetchone()
            daily = connection.execute(
                "SELECT calls FROM llm_daily_usage WHERE usage_day=?", (day,)
            ).fetchone()
            if session and session[0] >= self.max_calls_per_session:
                raise LLMBudgetExceeded("Per-session LLM call budget exhausted")
            if daily and daily[0] >= self.daily_budget:
                raise LLMBudgetExceeded("Daily LLM call budget exhausted")
            connection.execute(
                """
                INSERT INTO llm_session_usage(usage_day,session_id,calls) VALUES(?,?,1)
                ON CONFLICT(usage_day,session_id) DO UPDATE SET calls=calls+1
                """,
                (day, session_id),
            )
            connection.execute(
                """
                INSERT INTO llm_daily_usage(usage_day,calls) VALUES(?,1)
                ON CONFLICT(usage_day) DO UPDATE SET calls=calls+1
                """,
                (day,),
            )
            connection.commit()

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMUnavailable(f"{self.provider.upper()}_API_KEY is not configured")
        try:
            if self._client_factory:
                self._client = self._client_factory(self.api_key, self.timeout_ms)
            elif self.provider == "openrouter":
                self._client = OpenRouterClient(self.api_key, self.timeout_ms)
            else:
                from google import genai
                from google.genai import types

                self._client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(timeout=self.timeout_ms),
                )
        except ImportError as exc:
            raise LLMUnavailable("The google-genai SDK is not installed") from exc
        return self._client

    @staticmethod
    def _status_code(error: Exception) -> int | None:
        status = getattr(error, "status_code", None) or getattr(error, "code", None)
        if status is None:
            response = getattr(error, "response", None)
            status = getattr(response, "status_code", None)
        try:
            return int(status)
        except (TypeError, ValueError):
            return None

    def _request(
        self,
        prompt: str,
        system: str | None,
        response_schema: Any,
        session_id: str,
    ) -> str:
        client = self._get_client()
        if self.provider == "openrouter":
            schema = self._schema_key(response_schema)

            def call() -> Any:
                return client.complete(self.model, prompt, system, schema)
        else:
            from google.genai import types

            config_options: dict[str, Any] = {
                "system_instruction": system,
                "temperature": 0.3,
            }
            if response_schema is not None:
                config_options["response_mime_type"] = "application/json"
                config_options["response_schema"] = response_schema
            request_config = types.GenerateContentConfig(**config_options)

            def call() -> Any:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=request_config,
                )
                return getattr(response, "text", None)

        for attempt in range(self.max_retries + 1):
            self._reserve_call(session_id)
            try:
                text = call()
                if not isinstance(text, str) or not text.strip():
                    raise LLMRequestError(f"{self.provider} returned an empty text response")
                return text.strip()
            except LLMBudgetExceeded:
                raise
            except Exception as exc:
                status = self._status_code(exc)
                retryable = status == 429 or (status is not None and 500 <= status < 600)
                if not retryable or attempt >= self.max_retries:
                    raise LLMRequestError(
                        f"{self.provider} request failed (status={status}): {exc}"
                    ) from exc
                delay = self.retry_base_seconds * (2 ** attempt)
                delay += random.uniform(0, self.retry_base_seconds)
                self._sleep(delay)
        raise LLMRequestError(f"{self.provider} retry loop ended unexpectedly")

    def generate_text(
        self,
        prompt: str,
        system: str | None = None,
        *,
        session_id: str = "default",
        response_schema: Any = None,
    ) -> str:
        """Generate and cache text while enforcing session and daily budgets."""
        cache_key = self._cache_key(prompt, system, response_schema)
        if self.cache_enabled:
            cached = self._read_cache(cache_key)
            if cached is not None:
                return cached
        result = self._request(
            prompt,
            system,
            response_schema,
            session_id or "default",
        )
        if self.cache_enabled:
            self._write_cache(cache_key, result)
        return result

    @staticmethod
    def _validate_json(data: Any, schema: Any) -> Any:
        if schema is None:
            return data
        if hasattr(schema, "model_validate"):
            return schema.model_validate(data)
        if isinstance(schema, dict):
            required = schema.get("required", [])
            if not isinstance(data, dict) or any(key not in data for key in required):
                raise ValueError("JSON response does not satisfy required schema fields")
            return data
        raise TypeError("schema must be a Pydantic model class or JSON Schema object")

    def generate_json(
        self,
        prompt: str,
        schema: Any,
        system: str | None = None,
        *,
        session_id: str = "default",
    ) -> Any:
        """Generate schema-validated JSON and retry once with validation feedback."""
        current_prompt = prompt
        for attempt in range(2):
            response = self.generate_text(
                current_prompt,
                system,
                session_id=session_id,
                response_schema=schema,
            )
            try:
                data = json.loads(_strip_code_fence(response))
                return self._validate_json(data, schema)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                if attempt:
                    raise LLMRequestError(
                        f"{self.provider} JSON did not validate after repair: {exc}"
                    ) from exc
                current_prompt = (
                    f"{prompt}\n\nThe previous response was invalid: {exc}. "
                    "Return only corrected JSON matching the requested schema."
                )
        raise LLMRequestError(f"{self.provider} JSON generation failed")


def _strip_code_fence(text: str) -> str:
    """Remove a ```json ... ``` wrapper that some models add around JSON."""
    value = text.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[1] if "\n" in value else ""
        if value.rstrip().endswith("```"):
            value = value.rstrip()[:-3]
    return value.strip()


_CLIENT = LLMClient()


def available() -> bool:
    """Return whether the configured SDK and API key are available."""
    return _CLIENT.available()


def generate(
    prompt: str,
    system: str | None = None,
    session_id: str = "default",
) -> str | None:
    """Compatibility wrapper used by agents; errors trigger a logged offline fallback."""
    try:
        return _CLIENT.generate_text(prompt, system, session_id=session_id)
    except LLMUnavailable as exc:
        logger.info("LLM unavailable; using stored content: %s", exc)
    except (LLMBudgetExceeded, LLMRequestError) as exc:
        logger.warning("LLM request skipped; using stored content: %s", exc)
    return None


def generate_json(
    prompt: str,
    schema: Any,
    system: str | None = None,
    session_id: str = "default",
) -> Any | None:
    """Compatibility wrapper for schema-validated agent generations."""
    try:
        return _CLIENT.generate_json(
            prompt,
            schema,
            system,
            session_id=session_id,
        )
    except LLMUnavailable as exc:
        logger.info("LLM unavailable; using the question bank: %s", exc)
    except (LLMBudgetExceeded, LLMRequestError) as exc:
        logger.warning("LLM JSON generation skipped; using the question bank: %s", exc)
    return None
