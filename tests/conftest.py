"""Shared fixtures: memory-mode settings, fresh registry, seeded scenario."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from kairos.config import Backend, Settings, override_settings
from kairos.core.events import Event, GeoPoint, SourceType
from kairos.core.registry import Registry

#: The test-suite API key. The whole suite runs with ``auth_disabled=false``
#: so every test exercises the real auth path.
TEST_API_KEY = "test-api-key-do-not-use-in-prod"

# Re-export at module level so tests that import ``tests.conftest`` (which is
# not a real package — there is no tests/__init__.py) can still get the
# constant via the pytest-style relative import. Pytest injects conftest
# into the import path of the test file.
__all__ = ["TEST_API_KEY"]


@pytest.fixture(autouse=True)
def _test_settings_env(monkeypatch):
    """Set the env vars the security layer reads at startup."""
    monkeypatch.setenv("KAIROS_API_KEY", TEST_API_KEY)
    monkeypatch.setenv("KAIROS_AUTH_DISABLED", "false")
    # Webhook tests point at a local loopback server; let them through.
    monkeypatch.setenv("KAIROS_WEBHOOK_ALLOW_INTERNAL", "true")
    # Generous limits so a single test does not exhaust a bucket.
    monkeypatch.setenv("KAIROS_RATE_LIMIT_PER_MIN", "1000")
    monkeypatch.setenv("KAIROS_RATE_LIMIT_WRITE_PER_MIN", "1000")
    monkeypatch.setenv("KAIROS_RATE_LIMIT_SIMULATE_PER_MIN", "1000")
    yield


@pytest.fixture()
def settings() -> Settings:
    s = Settings.from_env()
    s.backend = Backend.MEMORY
    s.api_key = TEST_API_KEY
    s.auth_disabled = False
    s.webhook_allow_internal = True
    s.rate_limit_per_min = 1000
    s.rate_limit_write_per_min = 1000
    s.rate_limit_simulate_per_min = 1000
    override_settings(s)  # keep the process-wide default in sync
    return s


@pytest.fixture()
def auth_headers() -> dict:
    return {"X-API-Key": TEST_API_KEY}


@pytest.fixture()
def registry(settings) -> Registry:
    reg = Registry.from_settings(settings)
    yield reg
    reg.close()


@pytest.fixture()
def supply_chain_graph(registry):
    """Prior-knowledge causal chain: quake -> port -> chips -> autos."""
    from kairos.graph import schema

    graph = registry.graph
    now = time.time()
    for name in ("Taitung earthquake", "Kaohsiung Port",
                 "semiconductor supply chain", "automotive production"):
        graph.add_node(schema.entity_id(name), schema.ENTITY, name=name)
    graph.add_node(schema.region_id("TW"), schema.REGION, name="TW")
    graph.add_edge(schema.entity_id("Taitung earthquake"),
                   schema.entity_id("Kaohsiung Port"), schema.CAUSES,
                   ts=now, confidence=0.85)
    graph.add_edge(schema.entity_id("Kaohsiung Port"),
                   schema.entity_id("semiconductor supply chain"), schema.CAUSES,
                   ts=now, confidence=0.7)
    graph.add_edge(schema.entity_id("semiconductor supply chain"),
                   schema.entity_id("automotive production"), schema.AFFECTS,
                   ts=now, confidence=0.6)
    graph.add_edge(schema.entity_id("Taitung earthquake"),
                   schema.region_id("TW"), schema.LOCATED_IN, ts=now)
    return graph


@pytest.fixture()
def quake_events() -> list[Event]:
    return [
        Event(
            source=SourceType.USGS,
            title="M6.8 earthquake strikes Taitung, Taiwan",
            text=("A magnitude 6.8 earthquake hit Taitung County; Kaohsiung Port "
                  "reports damage and semiconductor shipments are delayed."),
            geo=GeoPoint(lat=22.9, lon=121.1, region="TW"),
            entities=["Taitung earthquake", "Kaohsiung Port"],
            severity=0.9,
        ),
        Event(
            source=SourceType.RSS,
            title="Semiconductor shortage feared after quake",
            text=("Analysts warn the earthquake could disrupt the semiconductor "
                  "supply chain and automotive production."),
            geo=GeoPoint(lat=22.6, lon=120.3, region="TW"),
            entities=["semiconductor supply chain", "automotive production"],
            severity=0.7,
        ),
    ]


@pytest.fixture()
def webhook_server():
    """Local HTTP receiver for webhook delivery tests."""
    received: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - stdlib naming
            body = self.rfile.read(int(self.headers.get("content-length", 0)))
            received.append(body)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield {"url": f"http://127.0.0.1:{server.server_address[1]}/hook",
           "received": received}
    server.shutdown()
