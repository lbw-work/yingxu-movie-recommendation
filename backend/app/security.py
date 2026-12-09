"""Session token hashing, UTC timestamps, and same-origin protection."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import secrets
from urllib.parse import urlparse

from fastapi import Request


class ApiError(Exception):
    """Structured API error rendered as {"code": ..., "message": ...}."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def generate_visitor_id() -> str:
    return secrets.token_hex(12)


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_same_origin(request: Request) -> None:
    """Reject cross-origin mutating requests when Origin/Referer is present."""
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return
    host = request.headers.get("host")
    if not host:
        return
    origin = request.headers.get("origin")
    if origin:
        parsed = urlparse(origin)
        if parsed.netloc and parsed.netloc.lower() != host.lower():
            raise ApiError(403, "cross_origin_forbidden", "禁止跨源写请求")
        return
    referer = request.headers.get("referer")
    if referer:
        parsed = urlparse(referer)
        if parsed.netloc and parsed.netloc.lower() != host.lower():
            raise ApiError(403, "cross_origin_forbidden", "禁止跨源写请求")
