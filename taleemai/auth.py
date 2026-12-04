"""Account validation, scrypt password hashes, JWTs, and privacy-preserving rate-limit keys."""
from datetime import datetime, timedelta, timezone
import base64
import hashlib
import hmac
import re
import secrets

import jwt

from . import config, store

_USERNAME = re.compile(r"^[a-zA-Z0-9_.-]{3,64}$")
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_PASSWORD_BYTES_MAX = 1024
_JWT_ISSUER = "taleemai"
_JWT_AUDIENCE = "taleemai-api"
_DUMMY_PASSWORD_HASH = None


class InvalidAccessToken(ValueError):
    """Raised when a bearer token is expired, malformed, or invalid."""


def normalize_username(username):
    normalized = username.strip().lower()
    if not _USERNAME.fullmatch(normalized):
        raise ValueError("username must be 3-64 letters, numbers, dots, underscores or hyphens")
    return normalized


def validate_password(password):
    if len(password) < 12:
        raise ValueError("password must be at least 12 characters")
    if len(password.encode("utf-8")) > _PASSWORD_BYTES_MAX:
        raise ValueError("password is too long")


def hash_password(password):
    validate_password(password)
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=64,
    )
    return "scrypt${}${}${}${}${}".format(
        _SCRYPT_N,
        _SCRYPT_R,
        _SCRYPT_P,
        base64.urlsafe_b64encode(salt).decode("ascii"),
        base64.urlsafe_b64encode(derived).decode("ascii"),
    )


def verify_password(password, encoded_hash):
    try:
        if len(password.encode("utf-8")) > _PASSWORD_BYTES_MAX:
            return False
        scheme, n_text, r_text, p_text, salt_text, expected_text = encoded_hash.split("$")
        if scheme != "scrypt":
            return False
        n, r, p = int(n_text), int(r_text), int(p_text)
        if (n, r, p) != (_SCRYPT_N, _SCRYPT_R, _SCRYPT_P):
            return False
        salt = base64.urlsafe_b64decode(salt_text.encode("ascii"))
        expected = base64.urlsafe_b64decode(expected_text.encode("ascii"))
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
    except (AttributeError, UnicodeEncodeError, ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def _dummy_hash():
    global _DUMMY_PASSWORD_HASH
    if _DUMMY_PASSWORD_HASH is None:
        _DUMMY_PASSWORD_HASH = hash_password("not-a-real-password-for-timing")
    return _DUMMY_PASSWORD_HASH


def register_student(username, password):
    normalized = normalize_username(username)
    encoded_hash = hash_password(password)
    return store.create_user(normalized, encoded_hash, "student")


def provision_staff(username, password, role):
    if role not in {"teacher", "admin"}:
        raise ValueError("staff role must be teacher or admin")
    normalized = normalize_username(username)
    encoded_hash = hash_password(password)
    return store.create_user(normalized, encoded_hash, role)


def authenticate(username, password):
    normalized = normalize_username(username)
    user = store.get_auth_user(normalized)
    password_hash = user["password_hash"] if user else _dummy_hash()
    password_matches = verify_password(password, password_hash)
    if not user or not user["active"] or not password_matches:
        return None
    return {key: value for key, value in user.items() if key != "password_hash"}


def _jwt_secret():
    secret = config.AUTH_JWT_SECRET
    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError("AUTH_JWT_SECRET must contain at least 32 bytes")
    if config.AUTH_ACCESS_TOKEN_MINUTES < 1:
        raise RuntimeError("AUTH_ACCESS_TOKEN_MINUTES must be positive")
    return secret


def ensure_jwt_ready():
    _jwt_secret()


def create_access_token(user):
    now = datetime.now(timezone.utc)
    expires = now + timedelta(minutes=config.AUTH_ACCESS_TOKEN_MINUTES)
    payload = {
        "sub": user["id"],
        "role": user["role"],
        "iss": _JWT_ISSUER,
        "aud": _JWT_AUDIENCE,
        "iat": now,
        "exp": expires,
        "jti": secrets.token_hex(16),
    }
    return jwt.encode(payload, _jwt_secret(), algorithm="HS256")


def decode_access_token(token):
    try:
        return jwt.decode(
            token,
            _jwt_secret(),
            algorithms=["HS256"],
            issuer=_JWT_ISSUER,
            audience=_JWT_AUDIENCE,
            options={"require": ["sub", "role", "iss", "aud", "iat", "exp", "jti"]},
        )
    except (jwt.InvalidTokenError, RuntimeError) as exc:
        raise InvalidAccessToken("invalid bearer token") from exc


def rate_bucket_key(scope, identity):
    material = f"{scope}:{identity}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()
