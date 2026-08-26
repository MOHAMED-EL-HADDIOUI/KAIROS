"""End-to-end: synthetic quake + supply-chain event through the full spine.

ingest → enrich → embed → knowledge graph → anomaly → meta-agent swarm →
Monte Carlo cascade → persisted assessment (memory backend, MockLLM).
"""

from __future__ import annotations

from kairos.graph import schema
from kairos.orchestrator import Orchestrator


def test_quake_flows_through_entire_pipeline(registry, quake_events):
    orch = Orchestrator(registry=registry)

    results = [orch.process(e) for e in quake_events]
    for result in results:
        assert result.enriched and result.embedded
        assert result.anomaly_score is not None

    # the high-severity quake crosses the trigger threshold
    triggered = [r for r in results if r.triggered_assessment]
    assert triggered, "severity 0.9 event must trigger an assessment"
    assessment_id = triggered[0].assessment_id
    assert assessment_id

    # assessment blob re-persisted AFTER cascade simulation attaches effects
    stored = registry.memory.get(f"assessment:{assessment_id}")
    assert stored["cascade_effects"], "stale-blob regression guard"
    probs = [eff["probability"] for eff in stored["cascade_effects"]]
    assert probs == sorted(probs, reverse=True), "effects ranked by probability"

    # the graph gained event/entity/region nodes; MockLLM extraction replaces
    # declared entities with ones parsed from the event text
    graph = registry.graph
    assert graph.get_node(schema.region_id("TW")) is not None
    port_node = graph.get_node("ent:kaohsiung port")
    assert port_node is not None and port_node["kind"] == schema.ENTITY
    linked = {n["id"] if isinstance(n, dict) else n
              for n in graph.neighbors("ent:kaohsiung port")}
    assert any(str(nid).startswith("evt_") for nid in linked)

    # broker + status bookkeeping
    assert len(orch.recent_events(limit=10)) >= 2
    status = orch.status()
    assert isinstance(status, dict)
    assert any(isinstance(v, (int, float)) and v >= 1 for v in status.values())


def test_duplicate_event_does_not_retrigger(registry, quake_events):
    orch = Orchestrator(registry=registry)

    first = orch.process(quake_events[0])
    assessments_after_first = len(registry.memory.keys("assessment:"))
    assert first.triggered_assessment

    second = orch.process(quake_events[0])  # same id -> deduped
    assert second.triggered_assessment is False
    assert second.assessment_id is None
    assert not second.graph_writes
    assert len(registry.memory.keys("assessment:")) == assessments_after_first


def test_forced_assessment_overrides_threshold(registry, quake_events):
    orch = Orchestrator(registry=registry)
    low_sev = quake_events[1].model_copy(update={"severity": 0.2})

    result = orch.process(low_sev, force_assess=True)
    assert result.enriched
    assert result.triggered_assessment and result.assessment_id
