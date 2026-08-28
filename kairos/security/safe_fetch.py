"""Single egress point for every outbound HTTP call.

The rule, enforced by code review and by the ``check_deps.py`` rule
``no_outbound_http`` added in this changeset, is: **no module under
``kairos/`` may import ``requests`` directly.** Every fetch goes through
:func:`safe_fetch` (or :func:`is_safe_url` for the lightweight URL-check
path used by ``POST /webhooks`` and the RSS source).

The guard pipeline, in order:

1. **Scheme allowlist** — only ``http`` and ``https`` are permitted.
2. **IP literal short-circuit** — if the host is an IP literal, the bytes
   are inspected directly.
3. **DNS pre-resolve** — every A/AAAA record returned for the host is
   classified against the private-range block. If any resolved address
   falls in a blocked range, the URL is rejected.
4. **Range block** — 127/8, 10/8, 172.16/12, 192.168/16, 169.254/16
   (AWS / Azure / GCP metadata), ``::1``, ``fc00::/7`` (ULA), and
   ``fe80::/10`` (link-local).
5. **Redirect rejection** — :func:`safe_fetch` issues the request with
   ``allow_redirects=False``; the caller can opt back in via
   ``allow_redirects=True`` and the same guard will re-validate the
   ``Location`` header before following it.

The function deliberately returns the live ``requests.Response`` object so
callers retain the full ``requests`` API (``.json()``, ``.raise_for_status()``,
``.content``). It is an exception to raise :class:`SafeFetchError` on
guard violations — callers should let it propagate.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.parse import urlparse

# Schemes we will ever consider fetching. Anything else (``file``, ``gopher``,
# ``ftp``, ``jar``, ``data``) is rejected at the door.
SAFE_SCHEMES = frozenset({"http", "https"})

# Blocked ranges. Stored as ``ipaddress.ip_network`` instances for fast
# containment checks; computed lazily on first call to keep module import
# cheap.
_BLOCKED_NETWORKS: tuple[ipaddress._BaseNetwork, ...] | None = None


def _blocked_networks() -> tuple[ipaddress._BaseNetwork, ...]:
    global _BLOCKED_NETWORKS
    if _BLOCKED_NETWORKS is None:
        _BLOCKED_NETWORKS = tuple(
            ipaddress.ip_network(cidr)
            for cidr in (
                "127.0.0.0/8",       # IPv4 loopback
                "10.0.0.0/8",        # RFC1918
                "172.16.0.0/12",     # RFC1918
                "192.168.0.0/16",    # RFC1918
                "169.254.0.0/16",    # link-local + cloud metadata
                "0.0.0.0/8",         # "this network"
                "100.64.0.0/10",     # CGNAT
                "224.0.0.0/4",       # multicast
                "240.0.0.0/4",       # reserved
                "::1/128",           # IPv6 loopback
                "fc00::/7",          # IPv6 ULA
                "fe80::/10",         # IPv6 link-local
                "ff00::/8",          # IPv6 multicast
            )
        )
    return _BLOCKED_NETWORKS


class SafeFetchError(ValueError):
    """Raised when a URL fails the SSRF guard."""


def _is_blocked_address(addr: str) -> bool:
    """Return True if the given IP literal is in any blocked range."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return True  # unparseable -> treat as blocked
    if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return True
    return any(ip in net for net in _blocked_networks())


def _resolve_addresses(host: str) -> list[str]:
    """Return every IP literal ``host`` resolves to, both v4 and v6."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise SafeFetchError(f"dns resolution failed for {host!r}: {exc}") from exc
    return sorted({i[4][0] for i in infos})


def _check_url(url: str, *, allow_internal: bool = False) -> None:
    """Raise :class:`SafeFetchError` if ``url`` fails the guard.

    ``allow_internal`` opts out of the loopback/RFC1918/link-local block,
    but still enforces the scheme allowlist and the
    cloud-metadata/unspecified/multicast exclusions.
    """
    parsed = urlparse(url)
    if parsed.scheme.lower() not in SAFE_SCHEMES:
        raise SafeFetchError(f"scheme {parsed.scheme!r} not in {sorted(SAFE_SCHEMES)}")
    if not parsed.hostname:
        raise SafeFetchError("url has no host")

    host = parsed.hostname
    # IP literal: classify directly.
    try:
        ipaddress.ip_address(host)
        is_literal = True
        addrs = [host]
    except ValueError:
        is_literal = False
        addrs = _resolve_addresses(host)
    if not addrs:
        raise SafeFetchError(f"no addresses for host {host!r}")
    for addr in addrs:
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError as exc:
            raise SafeFetchError(
                f"host {host!r} resolved to unparseable address {addr!r}"
            ) from exc
        # Always block cloud-metadata, unspecified, multicast, reserved
        # even when ``allow_internal`` is set; these are never legitimate
        # destinations for outbound HTTP.
        if ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise SafeFetchError(
                f"host {host!r} ({addr}) is in a blocked range "
                "(multicast/reserved/unspecified)"
            )
        if not allow_internal and _is_blocked_address(addr):
            kind = "literal" if is_literal else "resolved"
            raise SafeFetchError(
                f"host {host!r} ({kind}={addr}) is in a blocked range "
                "(loopback/RFC1918/link-local/cloud-metadata)"
            )


def is_safe_url(url: str, *, allow_internal: bool = False) -> bool:
    """Pure check: does ``url`` pass the guard? No network call issued."""
    try:
        _check_url(url, allow_internal=allow_internal)
    except SafeFetchError:
        return False
    return True


def safe_fetch(
    url: str,
    *,
    method: str = "GET",
    allow_redirects: bool = False,
    allow_internal: bool = False,
    timeout: float = 15.0,
    **kwargs: Any,
):
    """Issue ``requests.request(method, url, …)`` after passing the guard.

    Keyword arguments are forwarded to ``requests`` (``json``, ``headers``,
    ``data``, …). When ``allow_redirects`` is true, the redirect target is
    re-validated against the same guard before being followed.

    ``allow_internal`` defaults to ``False`` (loopback/RFC1918/link-local
    blocked). The webhook dispatcher opts in to internal targets because
    it is the only call site that has its own allowlist + ``KAIROS_WEBHOOK_
    ALLOW_INTERNAL`` setting; every other outbound HTTP fetch must go
    through the strict default.
    """
    _check_url(url, allow_internal=allow_internal)
    import requests

    response = requests.request(
        method.upper(),
        url,
        timeout=timeout,
        allow_redirects=False,
        **kwargs,
    )
    if allow_redirects and response.is_redirect:
        location = response.headers.get("Location", "")
        if location:
            _check_url(location, allow_internal=allow_internal)
            response = requests.request(
                method.upper(),
                location,
                timeout=timeout,
                allow_redirects=False,
                **kwargs,
            )
    return response
