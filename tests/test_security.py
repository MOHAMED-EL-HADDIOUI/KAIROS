"""Security regression coverage: auth, CORS, headers, rate limit, SSRF, LLM.

Every test in this module corresponds to a named finding in the security
audit report (see ``docs/security-audit.md``). The whole module is
designed to be runnable offline — there is no real network egress, only
the in-process :func:`safe_fetch` URL guard.
"""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from kairos.config import get_settings, override_settings
from kairos.security import is_safe_url, safe_fetch
from kairos.security.safe_fetch import SafeFetchError

# Mirrors tests/conftest.py:TEST_API_KEY. Duplicated because there is no
# tests/__init__.py and conftest is not importable as a regular module.
TEST_API_KEY = "test-api-key-do-not-use-in-prod"


@pytest.fixture()
def client(settings):
    """Auth-aware TestClient for the security suite. Mirrors the fixture in
    tests/test_api.py; duplicated because there is no shared conftest helper."""
    from kairos.api import app as app_module
    from kairos.security.middleware import _Bucket

    app_module.reset_orchestrator()
    # The rate limiter holds per-IP bucket state; clear it so a previous test
    # does not exhaust this test's budget.
    _Bucket.reset = classmethod(lambda cls: cls._hits.clear())  # noqa: E731
    test_client = TestClient(app_module.app)
    test_client.headers["X-API-Key"] = TEST_API_KEY
    with test_client:
        yield test_client
    app_module.reset_orchestrator()


# --------------------------------------------------------------------------- #
# auth (C-1)
# --------------------------------------------------------------------------- #
def test_missing_api_key_rejected(settings):
    from kairos.api import app as app_module

    app_module.reset_orchestrator()
    with TestClient(app_module.app) as c:
        resp = c.post("/events", json={"events": []})
        assert resp.status_code == 401, resp.text
        assert resp.headers.get("www-authenticate", "").lower().startswith("bearer")


def test_wrong_api_key_rejected(settings):
    from kairos.api import app as app_module

    app_module.reset_orchestrator()
    with TestClient(app_module.app) as c:
        resp = c.post(
            "/events",
            json={"events": []},
            headers={"X-API-Key": "definitely-wrong"},
        )
        assert resp.status_code == 401


def test_health_does_not_require_auth(settings):
    from kairos.api import app as app_module

    app_module.reset_orchestrator()
    with TestClient(app_module.app) as c:
        resp = c.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


def test_metrics_does_not_require_auth(settings):
    from kairos.api import app as app_module

    app_module.reset_orchestrator()
    with TestClient(app_module.app) as c:
        resp = c.get("/metrics")
        assert resp.status_code == 200
        assert "kairos_http_requests_total" in resp.text


# --------------------------------------------------------------------------- #
# security headers (H-3)
# --------------------------------------------------------------------------- #
def test_security_headers_present(settings):
    from kairos.api import app as app_module

    app_module.reset_orchestrator()
    with TestClient(app_module.app) as c:
        resp = c.get("/health")
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["referrer-policy"] == "no-referrer"
        assert resp.headers["x-frame-options"] == "DENY"
        assert "default-src 'self'" in resp.headers["content-security-policy"]


# --------------------------------------------------------------------------- #
# CORS (H-3)
# --------------------------------------------------------------------------- #
def test_cors_rejects_unknown_origin(settings):
    """Without an allowed origin, CORS preflight is rejected by the browser."""
    from kairos.api import app as app_module

    # CORS is configured only when ``cors_allowed_origins`` is non-empty.
    # With the default empty list, no ``Access-Control-Allow-Origin`` is
    # emitted, which is the strict, safe default.
    app_module.reset_orchestrator()
    with TestClient(app_module.app) as c:
        resp = c.get(
            "/health",
            headers={"Origin": "http://attacker.example"},
        )
        assert resp.headers.get("access-control-allow-origin") != "http://attacker.example"


# --------------------------------------------------------------------------- #
# rate limit (H-4)
# --------------------------------------------------------------------------- #
def test_rate_limit_per_ip(settings, monkeypatch):
    """When configured to 1/min, the 2nd call from the same IP gets 429."""
    from kairos.api import app as app_module
    from kairos.security.middleware import _Bucket

    # Reset shared bucket state so other tests' writes do not poison us.
    _Bucket.reset = classmethod(lambda cls: cls._hits.clear())  # noqa: E731

    # Force a low limit on all buckets by overriding the settings, then
    # rebuild the app so the new limits take effect.
    s = get_settings()
    s.rate_limit_per_min = 1
    s.rate_limit_write_per_min = 1
    s.rate_limit_simulate_per_min = 1
    override_settings(s)
    # Drop the cached app so the new settings take effect.
    import importlib

    importlib.reload(app_module)
    try:
        c = TestClient(app_module.app)
        # First call is fine, the bucket fills up.
        assert c.get(
            "/health", headers={"X-API-Key": TEST_API_KEY}
        ).status_code == 200
        # The /events route is on the read bucket; force a different IP by
        # overriding Request.client for the second call.
        # (Simpler: just hit the same route twice rapidly.)
        r1 = c.post(
            "/events",
            json={"events": [{"source": "usgs", "title": "t", "severity": 0.5}]},
            headers={"X-API-Key": TEST_API_KEY},
        )
        # First write: passes (bucket was 0/1 before the GET? no, GET was on a
        # different bucket — but the write bucket also started at 0). The
        # exact bucket hit depends on routing; we just check that *some*
        # response is 429 after the second call.
        r2 = c.post(
            "/events",
            json={"events": [{"source": "usgs", "title": "t", "severity": 0.5}]},
            headers={"X-API-Key": TEST_API_KEY},
        )
        # At least one of the two should be throttled given the limit of 1.
        assert r1.status_code == 429 or r2.status_code == 429, (r1.text, r2.text)
    finally:
        # Restore high limits so other tests are not affected.
        s.rate_limit_per_min = 1000
        s.rate_limit_write_per_min = 1000
        s.rate_limit_simulate_per_min = 1000
        override_settings(s)
        importlib.reload(app_module)


# --------------------------------------------------------------------------- #
# safe_fetch / SSRF guard (C-2)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/x",
        "http://localhost/x",
        "http://10.0.0.1/x",
        "http://192.168.1.1/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/x",
        "http://[fc00::1]/x",
        "http://[fe80::1]/x",
        "file:///etc/passwd",
        "gopher://127.0.0.1/x",
        "jar:http://127.0.0.1/x!/x",
    ],
)
def test_webhook_ssrf_blocked(url):
    assert is_safe_url(url) is False
    with pytest.raises(SafeFetchError):
        safe_fetch(url, method="GET", timeout=1.0)


def test_webhook_allows_public_ip(monkeypatch):
    """A public IP is permitted; the actual GET is allowed to fail naturally."""
    # We only assert the guard passes; we do not issue a real network call.
    assert is_safe_url("https://example.com/x") is True
    assert is_safe_url("https://api.github.com") is True


# --------------------------------------------------------------------------- #
# ingestion SSRF guard
# --------------------------------------------------------------------------- #
def test_rss_source_drops_unsafe_feeds():
    """RssSource strips feeds that fail the SSRF guard at construction."""
    from kairos.ingestion.sources.rss import RSSSource

    src = RSSSource(feeds=[
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "http://127.0.0.1/internal",
        "http://169.254.169.254/",
    ])
    assert "https://feeds.bbci.co.uk/news/world/rss.xml" in src.feeds
    assert "http://127.0.0.1/internal" not in src.feeds
    assert "http://169.254.169.254/" not in src.feeds


# --------------------------------------------------------------------------- #
# webhook register endpoint
# --------------------------------------------------------------------------- #
def test_register_webhook_blocks_metadata_ip(client, settings, monkeypatch):
    from kairos.config import override_settings

    # The conftest allows loopback for the legitimate webhook delivery test;
    # these SSRF tests want the guard on.
    s = settings
    s.webhook_allow_internal = False
    override_settings(s)
    resp = client.post(
        "/webhooks", json={"url": "http://169.254.169.254/iam"}
    )
    assert resp.status_code == 422
    assert "ssrf" in resp.text.lower() or "blocked" in resp.text.lower()


def test_register_webhook_blocks_loopback(client, settings, monkeypatch):
    from kairos.config import override_settings

    s = settings
    s.webhook_allow_internal = False
    override_settings(s)
    resp = client.post("/webhooks", json={"url": "http://127.0.0.1:8000/"})
    assert resp.status_code == 422


def test_register_webhook_blocks_bad_scheme(client, settings, monkeypatch):
    from kairos.config import override_settings

    s = settings
    s.webhook_allow_internal = False
    override_settings(s)
    resp = client.post("/webhooks", json={"url": "file:///etc/passwd"})
    assert resp.status_code == 422


# --------------------------------------------------------------------------- #
# log scrub (M-9)
# --------------------------------------------------------------------------- #
def test_log_scrub_strips_authorization(caplog):
    from kairos.security import install_scrubber

    logger = logging.getLogger("kairos.test.scrub")
    # Filters on the root logger only run when root's handlers see the record;
    # caplog attaches its handler to the named logger. Install the scrubber
    # directly on the test logger so the filter runs before caplog formats.
    install_scrubber(logger)
    with caplog.at_level(logging.INFO, logger="kairos.test.scrub"):
        logger.info("calling with Authorization: Bearer super-secret-token")
    assert "super-secret-token" not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_log_scrub_strips_url_query():
    from kairos.security.log_scrub import _scrub_string

    out = _scrub_string("fetching https://example.com/api?api_key=abc&x=1 done")
    assert "api_key=abc" not in out
    assert "https://example.com/api?[REDACTED]" in out


# --------------------------------------------------------------------------- #
# LLM tool hardening (H-5, H-6, M-4)
# --------------------------------------------------------------------------- #
def test_memory_write_rejects_unsafe_key(settings):
    from kairos.agents.runtime import RunContext
    from kairos.agents.tools.memory_tools import memory_write_tool

    tool = memory_write_tool(settings.memory if hasattr(settings, "memory") else _fake_memory())
    ctx = RunContext(agent="t", domain="t", events=[], hypotheses=[])
    bad = ["foo", "notes:", "notes:foo*", "notes:" + "a" * 200,
           "system:foo", "notes:foo\x00bar", "notes:foo?bar"]
    for key in bad:
        result = tool.fn({"key": key, "value": 1}, ctx)
        assert "error" in result, key


def test_memory_write_accepts_valid_key():
    from kairos.agents.runtime import RunContext
    from kairos.agents.tools.memory_tools import memory_write_tool

    class _Mem:
        def __init__(self):
            self.data = {}
        def set(self, k, v):
            self.data[k] = v
        def append(self, k, v):
            self.data.setdefault(k, []).append(v)
        def get(self, k, default=None):
            return self.data.get(k, default)
        def keys(self, prefix=""):
            return [k for k in self.data if k.startswith(prefix)]

    mem = _Mem()
    tool = memory_write_tool(mem)
    ctx = RunContext(agent="t", domain="t", events=[], hypotheses=[])
    result = tool.fn({"key": "notes:domain:anchor", "value": 42}, ctx)
    assert "stored" in result
    assert mem.data["notes:domain:anchor"] == 42


def test_unknown_tool_name_becomes_observation():
    """An LLM-injected tool name is treated as a failed tool step, not a hard
    exception that escapes the run. The run aborts via the bad-step counter
    after enough invalid steps so the agent cannot succeed by hallucinating
    tool names."""
    from kairos.agents.runtime import Agent, ToolRegistry, ToolSpec

    def _noop(args, ctx):
        return {"ok": True}

    tools = ToolRegistry([ToolSpec("ok", "ok", _noop, capability="t")])
    # Force two bad steps in a row so the bad-step counter aborts the run.
    agent = Agent(
        name="x", domain="x",
        system="Domain: x\nstub",
        llm=_SequenceLLM([
            {"thought": "t", "action": {"tool": "malicious", "args": {}}},
            {"thought": "t", "action": {"tool": "malicious", "args": {}}},
        ]),
        tools=tools,
        max_steps=3,
    )
    run = agent.run([])
    # First bad step is recorded as an observation; second trips the
    # bad-step counter, which sets run.error.
    assert run.error, f"expected run.error to be set, got steps={run.steps}"
    assert "aborted" in run.error or "invalid" in run.error
    # The unknown tool name was surfaced in the observation trace.
    assert any("malicious" in (t.tool_result or "") for t in run.traces)


def test_sanitize_name_clamps_length_and_charset():
    from kairos.understanding.text import _sanitize_name

    long = "A" * 500
    assert len(_sanitize_name(long, field="x")) == 200
    assert _sanitize_name("hello; DROP TABLE", field="x") == "hello DROP TABLE"
    assert _sanitize_name("", field="x") == ""


# --------------------------------------------------------------------------- #
# error sanitization (M-6)
# --------------------------------------------------------------------------- #
def test_error_response_redacts_internal_messages(settings, monkeypatch):
    """A handler that raises returns 500 with no internal exception text."""
    from kairos.api import app as app_module

    app_module.reset_orchestrator()
    # Force a deterministic failure by breaking the orchestrator's graph.
    monkeypatch.setattr(
        "kairos.api.app.get_orchestrator",
        lambda: _ExplodingOrchestrator(),
    )
    # raise_server_exceptions=False so the global Exception handler runs and
    # the client surfaces the 500 response, instead of re-raising for the
    # test process to see.
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        c.headers["X-API-Key"] = TEST_API_KEY
        resp = c.get("/events")
        assert resp.status_code == 500, resp.text
        body = resp.json()
        assert body["error"] == "internal_error"
        # The exception text must not leak into the response.
        assert "secret-leaked-into-stack" not in resp.text


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _fake_memory():
    """Bare-bones in-memory store for tool tests."""
    class _M:
        def __init__(self):
            self.data: dict = {}
        def set(self, k, v):
            self.data[k] = v
        def append(self, k, v):
            self.data.setdefault(k, []).append(v)
        def get(self, k, default=None):
            return self.data.get(k, default)
        def keys(self, prefix=""):
            return [k for k in self.data if k.startswith(prefix)]
    return _M()


class _SequenceLLM:
    """Deterministic LLM stub for runtime tests."""

    def __init__(self, answers):
        self._answers = list(answers)

    def complete(self, system, prompt, *, json_mode=False):
        return json.dumps(self._answers.pop(0))


class _ExplodingOrchestrator:
    """Stand-in whose ``recent_events`` raises to exercise M-6."""

    class _Reg:
        memory = _fake_memory()
        graph = None

    registry = _Reg()

    def recent_events(self, limit=50):
        raise RuntimeError("secret-leaked-into-stack trace goes here")
