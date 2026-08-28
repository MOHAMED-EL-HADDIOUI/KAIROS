"""Cross-cutting security primitives: SSRF guard, API key auth, request hardening.

This package is the single source of truth for every outbound HTTP call
(``safe_fetch``), every API authentication decision (``api_key``), and every
security-related request middleware (``middleware``).

Conventions
-----------
* All public functions are pure and dependency-light so they can be tested
  without a running app.
* No module under ``kairos/`` should import ``requests`` directly. Use
  :func:`kairos.security.safe_fetch.safe_fetch` instead — that is the only
  function in the codebase allowed to issue outbound HTTP.
"""

from __future__ import annotations

from kairos.security.api_key import APIKeyAuth
from kairos.security.log_scrub import ScrubbingFilter, install_scrubber
from kairos.security.middleware import (
    RateLimiter,
    SecurityHeadersMiddleware,
    install_security,
)
from kairos.security.safe_fetch import (
    SAFE_SCHEMES,
    SafeFetchError,
    is_safe_url,
    safe_fetch,
)

__all__ = [
    "APIKeyAuth",
    "RateLimiter",
    "SAFE_SCHEMES",
    "SafeFetchError",
    "ScrubbingFilter",
    "SecurityHeadersMiddleware",
    "install_scrubber",
    "install_security",
    "is_safe_url",
    "safe_fetch",
]
