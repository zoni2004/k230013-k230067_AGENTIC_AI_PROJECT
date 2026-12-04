import os
import sys
import json
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Read settings from a local .env (never committed) so keys need not be set per terminal.
# Variables already set in the environment win. Skipped under pytest for reproducible tests.
if "pytest" not in sys.modules and not os.getenv("TALEEMAI_SKIP_DOTENV"):
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
DB_PATH = os.getenv("TALEEMAI_DB", str(ROOT / "taleemai.db"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")  # change to any model your key supports
# OpenRouter (https://openrouter.ai) is an alternative: one key, many models.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
if GEMINI_API_KEY.startswith("sk-or-") and not OPENROUTER_API_KEY:
    # An OpenRouter key pasted on the Gemini line: use it with OpenRouter.
    OPENROUTER_API_KEY, GEMINI_API_KEY = GEMINI_API_KEY, ""
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-haiku-5.5")
# "gemini" or "openrouter"; by default OpenRouter is used when only its key is set.
LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER", "openrouter" if OPENROUTER_API_KEY and not GEMINI_API_KEY else "gemini"
).strip().lower()
LLM_REQUEST_TIMEOUT_SECONDS = float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "30"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
LLM_RETRY_BASE_SECONDS = float(os.getenv("LLM_RETRY_BASE_SECONDS", "0.5"))
LLM_MAX_CALLS_PER_SESSION = int(os.getenv("LLM_MAX_CALLS_PER_SESSION", "20"))
LLM_DAILY_BUDGET = int(os.getenv("LLM_DAILY_BUDGET", "100"))
LLM_CACHE_ENABLED = os.getenv("LLM_CACHE_ENABLED", "1").strip().lower() in {
    "1", "true", "yes",
}
AUTH_JWT_SECRET = os.getenv("AUTH_JWT_SECRET", "")
AUTH_ACCESS_TOKEN_MINUTES = int(os.getenv("AUTH_ACCESS_TOKEN_MINUTES", "30"))
AUTH_REGISTER_LIMIT = int(os.getenv("AUTH_REGISTER_LIMIT", "5"))
AUTH_LOGIN_LIMIT = int(os.getenv("AUTH_LOGIN_LIMIT", "5"))
AUTH_RATE_WINDOW_SECONDS = int(os.getenv("AUTH_RATE_WINDOW_SECONDS", "60"))
API_REQUEST_LIMIT = int(os.getenv("API_REQUEST_LIMIT", "30"))

INGEST_VECTOR_BACKEND = os.getenv("INGEST_VECTOR_BACKEND", "chroma").lower()
INGEST_EMBEDDING_MODEL = os.getenv(
    "INGEST_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
)
CHROMA_PATH = Path(os.getenv("TALEEMAI_CHROMA_PATH", str(DATA / "chroma")))
FAISS_PATH = Path(os.getenv("TALEEMAI_FAISS_PATH", str(DATA / "faiss")))

MASTERY_THRESHOLD = 0.85   # P(known) needed to move on
PRIOR_MASTERY = 0.30       # BKT prior P(L0)
MAX_RETEACHES = 2          # then escalate to a human teacher

_RETRIEVAL_DEFAULTS = {
    "min_dense_similarity": 0.30,
    "min_margin": 0.08,
    "min_query_term_coverage": 0.35,
    "lexical_min_similarity": 0.06,
    "lexical_min_query_term_coverage": 0.50,
}
_THRESHOLDS_PATH = DATA / "retrieval_thresholds.json"
try:
    _retrieval_thresholds = json.loads(_THRESHOLDS_PATH.read_text(encoding="utf-8"))
    if not isinstance(_retrieval_thresholds, dict):
        raise ValueError("threshold file must contain a JSON object")
except FileNotFoundError:
    _retrieval_thresholds = {}
except (json.JSONDecodeError, ValueError) as exc:
    logging.getLogger(__name__).warning(
        "Ignoring invalid retrieval threshold file %s: %s", _THRESHOLDS_PATH, exc
    )
    _retrieval_thresholds = {}

def _retrieval_setting(env_name, json_name):
    value = os.getenv(env_name)
    if value is not None:
        return float(value)
    return float(_retrieval_thresholds.get(json_name, _RETRIEVAL_DEFAULTS[json_name]))


MIN_DENSE_SIMILARITY = _retrieval_setting("MIN_DENSE_SIMILARITY", "min_dense_similarity")
MIN_MARGIN = _retrieval_setting("MIN_MARGIN", "min_margin")
MIN_QUERY_TERM_COVERAGE = _retrieval_setting(
    "MIN_QUERY_TERM_COVERAGE", "min_query_term_coverage"
)
LEXICAL_MIN_SIMILARITY = _retrieval_setting(
    "LEXICAL_MIN_SIMILARITY", "lexical_min_similarity"
)
LEXICAL_MIN_QUERY_TERM_COVERAGE = _retrieval_setting(
    "LEXICAL_MIN_QUERY_TERM_COVERAGE", "lexical_min_query_term_coverage"
)
