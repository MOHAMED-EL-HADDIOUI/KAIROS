"""Log scrubber: strip secrets from log records before they leave the process.

A :class:`logging.Filter` that rewrites the formatted log message in
place, redacting well-known secret-shaped patterns:

* ``Authorization: Bearer …``
* ``X-API-Key: …``
* ``password=…`` / ``api_key=…`` in URL query strings and JSON bodies
* the entire query string of any URL that contains ``?``

The filter is installed on the root logger by :func:`install_scrubber`
(once, idempotently) and is a no-op for records whose message is not a
string. The original ``record.msg`` is mutated rather than the formatted
text, so downstream handlers see the scrubbed version.
"""

from __future__ import annotations

import logging
import re

__all__ = ["ScrubbingFilter", "install_scrubber"]

#: Patterns are tried in order. Each captures the prefix; the suffix is dropped.
#: The ``[\w./+=-]+`` group eats the credential plus a trailing ``Bearer …``
#: or ``Basic …`` token that is whitespace-separated, so ``Authorization:
#: Bearer abc.def`` does not leave ``abc.def`` visible.
_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(authorization\s*[:=]\s*)(?:bearer|basic|token)?\s*[\w./+=-]+"),
    re.compile(r"(?i)(x-api-key\s*[:=]\s*)[\w./+=-]+"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)[\w./+=-]+"),
    re.compile(r"(?i)(password\s*[:=]\s*)[\w./+=-]+"),
    re.compile(r"(?i)(secret\s*[:=]\s*)[\w./+=-]+"),
    re.compile(r"(?i)(token\s*[:=]\s*)[\w./+=-]+"),
)

#: Strip ``?…`` from any URL-shaped substring (http://, https://, wss://, …).
_URL_QUERY = re.compile(r"((?:https?|wss?)://[^\s\"'<>]*?)\?[^ \s\"'<>]*")


def _scrub_string(text: str) -> str:
    out = text
    for pat in _PATTERNS:
        out = pat.sub(r"\1[REDACTED]", out)
    out = _URL_QUERY.sub(r"\1?[REDACTED]", out)
    return out


class ScrubbingFilter(logging.Filter):
    """Rewrite ``record.msg`` and ``record.args`` to strip secrets."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 - logging must never raise
            return True
        scrubbed = _scrub_string(msg)
        if scrubbed != msg:
            # Replace both raw and formatted; the formatter is what
            # downstream handlers will see.
            record.msg = scrubbed
            record.args = ()
        return True


_INSTALLED = False


def install_scrubber(logger: logging.Logger | None = None) -> None:
    """Attach :class:`ScrubbingFilter` to ``logger`` (root by default)."""
    global _INSTALLED
    if _INSTALLED and logger is None:
        return
    target = logger or logging.getLogger()
    target.addFilter(ScrubbingFilter())
    if logger is None:
        _INSTALLED = True
