"""HTTP surface: FastAPI endpoints through TestClient (memory backend)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from kairos.api.alerts import AlertEngine, WebhookDispatcher
from kairos.core.events import AlertLevel, Hypothesis, RiskAssessment

# Mirrors tests/conftest.py:TEST_API_KEY. Duplicated because there is no
# tests/__init__.py and conftest is not importable as a regular module.
TEST_API_KEY = "test-api-key-do-not-use-in-prod"


@pytest.fixture()
def client(settings):
    from kairos.api import app as app_module

    app_module.reset_orchestrator()
    test_client = TestClient(app_module.app)
    test_client.headers["X-API-Key"] = TEST_API_KEY
    with test_client:
        yield test_client
    app_module.reset_orchestrator()


@pytest.fixture()
def seeded(client, quake_events):
    payload = {"events": [e.model_dump(mode="json") for e in quake_events]}
    resp = client.post("/events", json=payload)
    assert resp.status_code == 200, resp.text
    return client


# -- system ------------------------------------------------------------------- #
def test_health_reports_ok(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["version"] and body["uptime_s"] >= 0.0


def test_metrics_exposes_prometheus_counters(seeded):
    text = seeded.get("/metrics").text
    assert "kairos_http_requests_total" in text
    assert "kairos_events_ingested_total" in text


# -- events --------------------------------------------------------------------- #
def test_single_event_auto_triggers_assessment(client):
    event = {
        "source": "usgs",
        "title": "M6.8 earthquake strikes Taitung, Taiwan",
        "text": "Kaohsiung Port reports damage; semiconductor shipments delayed.",
        "geo": {"lat": 22.9, "lon": 121.1, "region": "TW"},
        "entities": ["Taitung earthquake", "Kaohsiung Port"],
        "severity": 0.9,
    }
    resp = client.post("/events", json={"events": [event]})
    assert resp.status_code == 200, resp.text
    result = resp.json()["results"][0]
    assert result["enriched"] and result["embedded"]
    assert result["graph_writes"]  # dict summary {nodes: .., edges: ..}
    assert result["triggered_assessment"] and result["assessment_id"]

    blob = client.get(f"/assessments/{result['assessment_id']}").json()
    assert blob["cascade_effects"], "assessment must re-persist simulated effects"


def test_batch_assess_returns_combined_assessment(seeded, quake_events):
    resp = seeded.post(
        "/events",
        json={"events": [e.model_dump(mode="json") for e in quake_events],
              "assess": True},
    )
    assert resp.status_code == 200, resp.text
    assessment = resp.json()["assessment"]
    assert assessment["scenario"].startswith("scenario:batch:")
    listed = seeded.get("/assessments?limit=5").json()
    assert any(a["id"] == assessment["id"] for a in listed)


def test_recent_events_listing(seeded):
    events = seeded.get("/events?limit=10").json()
    assert len(events) == 2
    assert {e["title"] for e in events} >= {"M6.8 earthquake strikes Taitung, Taiwan"}


# -- risk & agents ---------------------------------------------------------------
def test_assess_uses_recent_window(seeded):
    resp = seeded.post("/assess", json={})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["hypotheses"] and 0.0 <= body["risk_score"] <= 1.0


def test_assess_without_events_conflicts(client):
    assert client.post("/assess", json={"use_recent": True}).status_code == 409
    assert client.post("/assess", json={"use_recent": False}).status_code == 422


def test_agent_traces_after_assessment(seeded):
    seeded.post("/assess", json={"scenario": "traces-test"})
    traces = seeded.get("/agents/traces?limit=10").json()
    assert traces, "specialist runs should be recorded"
    assert "agent" in traces[0]


# -- knowledge graph & simulation ---------------------------------------------------
def test_graph_node_and_neighbors(seeded):
    node = seeded.post("/graph/query",
                       json={"mode": "node", "center": "reg:TW"}).json()
    assert node["kind"] == "REGION"

    neighbors = seeded.post(
        "/graph/query",
        json={"mode": "neighbors", "center": "ent:kaohsiung port"},
    ).json()
    ids = {n["id"] if isinstance(n, dict) else n for n in neighbors}
    # the port entity is linked to its source event node
    assert ids and any(str(i).startswith("evt_") for i in ids)


def test_graph_subgraph_stats_and_unknown_center(seeded):
    sub = seeded.post("/graph/query",
                      json={"mode": "subgraph", "center": "reg:TW", "depth": 2})
    assert sub.status_code == 200 and sub.json()["nodes"]

    stats = seeded.get("/graph/stats").json()
    assert stats["nodes"] >= 5 and stats["edges"] >= 4

    missing = seeded.post("/graph/query",
                          json={"mode": "node", "center": "ent:nonexistent"})
    assert missing.status_code == 404


def test_simulate_endpoint(seeded):
    resp = seeded.post(
        "/simulate",
        json={"sources": ["ent:kaohsiung port"], "runs": 150, "severity": 1.0},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["nodes"] and body["runs"] == 150
    assert body["unresolved_sources"] == []
    assert body["backend"] in ("python", "rust")

    partial = seeded.post("/simulate",
                          json={"sources": ["ent:kaohsiung port", "ent:ghost"]})
    assert partial.json()["unresolved_sources"] == ["ent:ghost"]

    empty = seeded.post("/simulate", json={"sources": []})
    assert empty.status_code == 422


# -- alerts & webhooks ------------------------------------------------------------
def _high_risk_assessment() -> RiskAssessment:
    return RiskAssessment(
        scenario="unit:critical",
        risk_score=0.9,
        summary="Simulated critical cascade",
        hypotheses=[Hypothesis(agent="eco-agent", domain="economic",
                               claim="Port closure cascades", confidence=0.9,
                               severity=0.9)],
    )


def test_alert_engine_persists_and_notifies(registry, webhook_server):
    dispatcher = WebhookDispatcher([webhook_server["url"]])
    engine = AlertEngine(registry.memory, webhooks=dispatcher)

    alert = engine.evaluate(_high_risk_assessment(), region="TW")
    assert alert is not None and alert.level is AlertLevel.CRITICAL
    assert alert.id in {a["id"] for a in registry.memory.get("alerts", [])}

    bodies = [json.loads(b) for b in webhook_server["received"]]
    assert bodies and bodies[0]["type"] == "kairos.systemic_risk"
    assert bodies[0]["alert"]["id"] == alert.id

    assert engine.evaluate(RiskAssessment(scenario="quiet", risk_score=0.1)) is None

    assert engine.acknowledge(alert.id) is True
    remaining = engine.list_alerts(unacknowledged_only=True)
    assert all(a["id"] != alert.id for a in remaining)
    assert engine.list_alerts(level=AlertLevel.CRITICAL)


def test_webhook_dispatcher_dedup_and_register(client, webhook_server):
    listed = client.get("/webhooks").json()
    assert listed["urls"] == []

    created = client.post("/webhooks", json={"url": webhook_server["url"]})
    assert created.status_code == 201 and created.json()["created"] is True
    duplicate = client.post("/webhooks", json={"url": webhook_server["url"]})
    assert duplicate.json()["created"] is False  # deduped

    removed = client.delete("/webhooks", params={"url": webhook_server["url"]})
    assert removed.status_code == 200
    again = client.delete("/webhooks", params={"url": webhook_server["url"]})
    assert again.status_code == 404
