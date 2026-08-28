"""Security headers and in-process rate limiter for the FastAPI surface.

Two middlewares, one installer:

* :class:`SecurityHeadersMiddleware` — adds ``X-Content-Type-Options``,
  ``Referrer-Policy``, ``X-Frame-Options``, ``Strict-Transport-Security``
  (opt-in), and a strict ``Content-Security-Policy`` to every response.
* :class:`RateLimiter` — token-bucket per client IP, three buckets
  (read / write / simulate) sized from :class:`Settings`.

:func:`install_security` wires both onto a :class:`fastapi.FastAPI`
instance plus the CORS middleware, and is the only entry point the API
module should call.
"""

from __future__ import annotations

import time
from collections import deque
from threading import Lock

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from kairos.api.metrics import METRICS
from kairos.config import Settings, get_settings
from kairos.security.api_key import OPEN_PATHS

__all__ = [
    "RateLimiter",
    "SecurityHeadersMiddleware",
    "install_security",
]

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Set baseline security headers on every response."""

    def __init__(self, app, *, hsts: bool = False) -> None:
        super().__init__(app)
        self._hsts = hsts

    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        for header, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)
        if self._hsts:
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=63072000; includeSubDomains",
            )
        return response


def _client_ip(request: Request) -> str:
    """Best-effort client IP. Falls back to ``unknown`` for test clients."""
    return request.client.host if request.client else "unknown"


class _Bucket:
    """Sliding-window counter: max ``limit`` events in the last 60s."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = now if now is not None else time.monotonic()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            cutoff = now - 60.0
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


class RateLimiter(BaseHTTPMiddleware):
    """Per-IP, per-bucket rate limiter; returns 429 when exhausted."""

    WRITE_PREFIXES = ("/events", "/assess", "/assessments", "/webhooks", "/graph", "/alerts", "/agents")
    SIMULATE_PATHS = frozenset({"/simulate"})

    def __init__(
        self,
        app,
        *,
        read_per_min: int,
        write_per_min: int,
        simulate_per_min: int,
    ) -> None:
        super().__init__(app)
        self._read = _Bucket(read_per_min)
        self._write = _Bucket(write_per_min)
        self._simulate = _Bucket(simulate_per_min)

    def _bucket_for(self, method: str, path: str) -> _Bucket:
        if path in self.SIMULATE_PATHS:
            return self._simulate
        if method != "GET" and any(path.startswith(p) for p in self.WRITE_PREFIXES):
            return self._write
        return self._read

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        if path in OPEN_PATHS:
            return await call_next(request)
        bucket = self._bucket_for(request.method, path)
        if not bucket.allow(_client_ip(request)):
            METRICS.inc("kairos_rate_limited_total", {"path": path})
            return Response(
                content='{"error":"rate_limited"}',
                status_code=429,
                media_type="application/json",
                headers={"Retry-After": "60"},
            )
        return await call_next(request)


def install_security(app: FastAPI, settings: Settings | None = None) -> None:
    """Attach the security headers, rate limiter, and CORS middleware."""
    s = settings or get_settings()
    # Security headers go on the outside so they apply even to error responses.
    app.add_middleware(SecurityHeadersMiddleware, hsts=s.hsts_enabled)
    app.add_middleware(
        RateLimiter,
        read_per_min=s.rate_limit_per_min,
        write_per_min=s.rate_limit_write_per_min,
        simulate_per_min=s.rate_limit_simulate_per_min,
    )
    if s.cors_allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=s.cors_allowed_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["X-API-Key", "Content-Type"],
            allow_credentials=False,
            max_age=600,
        )
