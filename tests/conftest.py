"""Shared fixtures: memory-mode settings, fresh registry, seeded scenario."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from kairos.config import Backend, Settings, override_settings
from kairos.core.events import Event, GeoPoint, SourceType
from kairos.core.registry import Registry


@pytest.fixture()
def settings() -> Settings:
    s = Settings.from_env()
    s.backend = Backend.MEMORY
    override_settings(s)  # keep the process-wide default in sync
    return s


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
