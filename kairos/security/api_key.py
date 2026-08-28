"""Single API-key authentication dependency for the FastAPI surface.

The dependency reads ``KAIROS_API_KEY`` from :class:`kairos.config.Settings`
and compares it (constant-time) against the ``X-API-Key`` request header.
Missing header, wrong key, and missing-on-server configurations all return
401 with a ``WWW-Authenticate: Bearer`` hint.

System endpoints (``/health``, ``/metrics``) skip the dependency. They are
listed in :data:`OPEN_PATHS` so the rate limiter middleware can use the same
allowlist.
"""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Request, status

from kairos.config import get_settings

__all__ = ["APIKeyAuth", "OPEN_PATHS"]

# Paths that are reachable without an API key. They are also exempt from
# the rate limiter (the metrics endpoint is polled by Prometheus and must
# not be throttled).
OPEN_PATHS: frozenset[str] = frozenset({"/health", "/metrics"})


def APIKeyAuth():
    """FastAPI dependency factory: returns a guard callable.

    Usage::

        @app.post("/events", dependencies=[Depends(APIKeyAuth())])
        def ingest_events(...): ...

    The factory pattern keeps the dependency easy to override in tests
    (swap it out with a ``pytest`` fixture).
    """

    async def _guard(request: Request) -> None:
        settings = get_settings()
        if settings.auth_disabled:
            return
        expected = settings.api_key
        if not expected:
            # In a real deployment ``from_env`` already raised; this branch
            # catches the case where the in-memory settings object was
            # constructed without going through ``from_env``.
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="server has no API key configured",
                headers={"WWW-Authenticate": "Bearer"},
            )
        provided = request.headers.get("X-API-Key", "")
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="invalid or missing X-API-Key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return _guard
