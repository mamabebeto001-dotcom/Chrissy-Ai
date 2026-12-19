"""Security primitives for API tokens. Authentication routes will build on these helpers."""
import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from hmac import compare_digest


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_token(token: str, token_hash: str) -> bool:
    return compare_digest(hash_token(token), token_hash)


def token_expiry(days: int = 30) -> datetime:
    return datetime.now(timezone.utc) + timedelta(days=days)
