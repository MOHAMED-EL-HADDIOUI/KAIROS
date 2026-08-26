"""Core layer: event schema, config, registry wiring, in-memory backends."""

from __future__ import annotations

from kairos.config import Backend, Settings
from kairos.core.events import AlertLevel, Event, GeoPoint, SourceType
from kairos.core.memory_backends import (
    InMemoryBroker,
    InMemoryKV,
    InMemoryVectorStore,
)


def test_event_defaults_and_keys():
    e = Event(source=SourceType.GDELT, title="hello world")
    assert e.id.startswith("evt_")
    assert e.ts.tzinfo is not None
    assert e.region_key() == "GLOBAL"
    assert e.topic_key() == "gdelt:general"
    e.entities = ["Oil Prices"]
    assert e.topic_key() == "gdelt:oil prices"
    e.geo = GeoPoint(region="US-CA")
    assert e.region_key() == "US-CA"


def test_geodesic_distance():
    sf = GeoPoint(lat=37.77, lon=-122.42)
    ny = GeoPoint(lat=40.71, lon=-74.01)
    d = sf.distance_km(ny)
    assert d is not None and 4000 < d < 4300
    assert GeoPoint(lat=1).distance_km(GeoPoint(lon=2)) is None


def test_alert_level_thresholds():
    assert AlertLevel.from_score(0.95) is AlertLevel.CRITICAL
    assert AlertLevel.from_score(0.70) is AlertLevel.WARNING
    assert AlertLevel.from_score(0.50) is AlertLevel.WATCH
    assert AlertLevel.from_score(0.10) is AlertLevel.INFO


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("KAIROS_BACKEND", "docker")
    monkeypatch.setenv("KAIROS_MC_RUNS", "77")
    s = Settings.from_env()
    assert s.backend is Backend.DOCKER
    assert s.monte_carlo_runs == 77


def test_broker_roundtrip():
    broker = InMemoryBroker()
    sub = broker.subscribe("t1")
    e = Event(title="x")
    broker.publish("t1", e)
    got = sub.poll(timeout=1)
    assert got is not None and got.id == e.id
    assert [h.id for h in broker.history("t1")] == [e.id]
    assert "t1" in broker.topics()


def test_vector_store_search_order():
    store = InMemoryVectorStore()
    store.upsert("a", [1.0, 0.0, 0.0, 0.0], {"tag": "a"})
    store.upsert("b", [0.9, 0.1, 0.0, 0.0])
    hits = store.search([1.0, 0.0, 0.0, 0.0], top_k=2)
    ids = [h[0] for h in hits]
    assert set(ids) == {"a", "b"}
    assert ids[0] in ("a", "b") and store.count() == 2


def test_kv_append_and_prefix():
    kv = InMemoryKV()
    kv.append("k.list", 1)
    kv.append("k.list", 2)
    kv.set("k.other", "x")
    assert kv.get("k.list") == [1, 2]
    assert sorted(kv.keys("k.")) == ["k.list", "k.other"]
    assert kv.get("missing", "dflt") == "dflt"


def test_registry_memory_mode(registry):
    assert registry.settings.backend is Backend.MEMORY
    from kairos.core.llm import MockLLM
    from kairos.graph.store_memory import MemoryGraphStore

    assert isinstance(registry.graph, MemoryGraphStore)
    assert isinstance(registry.llm, MockLLM)
