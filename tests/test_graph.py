"""Graph layer: store semantics, schema helpers, build glue, GraphRAG."""

from __future__ import annotations

import pytest

from kairos.core.events import Event, GeoPoint, SourceType
from kairos.graph import schema
from kairos.graph.build import ingest_extraction
from kairos.graph.store_memory import MemoryGraphStore


def test_schema_ids_and_normalization():
    assert schema.entity_id("  Oil   Prices ") == "ent:oil prices"
    assert schema.region_id("tw") == "reg:TW"
    assert schema.event_node_id("evt_x") == "evt_x"
    assert schema.confidence_for(schema.LOCATED_IN) == 1.0
    assert schema.CAUSES in schema.CAUSAL_EDGE_KINDS


def test_node_upsert_semantics():
    g = MemoryGraphStore()
    g.add_node("ent:a", schema.ENTITY, name="a")
    g.add_node("ent:a", schema.ENTITY, name="a", severity=0.5)  # merge attrs
    node = g.get_node("ent:a")
    assert node["name"] == "a" and node["severity"] == 0.5


def test_edge_upsert_keeps_temporal_log():
    g = MemoryGraphStore()
    g.add_edge("a", "b", schema.CAUSES, ts=1, confidence=0.4)
    g.add_edge("a", "b", schema.CAUSES, ts=2, confidence=0.9)
    edges = [e for e in g.edges() if e["src"] == "a" and e["dst"] == "b"]
    assert len(edges) == 1 and edges[0]["confidence"] == 0.9
    assert len(g.edges_since(1.5)) == 1


def test_causal_paths_skip_non_causal_kinds():
    g = MemoryGraphStore()
    g.add_edge("a", "b", schema.MENTIONS)          # not causal
    g.add_edge("a", "b2", schema.CAUSES, confidence=0.9)
    paths = g.causal_paths("a", max_depth=3)
    targets = {p[-1] for p in paths}
    assert "b2" in targets and "b" not in targets


def test_subgraph_depth():
    g = MemoryGraphStore()
    g.add_edge("a", "b", schema.CAUSES)
    g.add_edge("b", "c", schema.CAUSES)
    sg = g.subgraph("a", depth=1)
    ids = {n["id"] for n in sg["nodes"]}
    assert {"a", "b"} <= ids and "c" not in ids


def test_ingest_extraction_structural_and_relations(registry):
    event = Event(
        source=SourceType.RSS,
        title="Quake disrupts port",
        text="...",
        geo=GeoPoint(region="JP"),
        entities=["Kaohsiung Port"],
        severity=0.8,
    )
    summary = ingest_extraction(registry.graph, event)  # no extraction yet
    assert summary["entities"] == 1
    ev = registry.graph.get_node(summary["event"])
    assert ev["kind"] == schema.EVENT and ev["severity"] == 0.8
    region_edge = registry.graph.get_node(summary["region"])
    assert region_edge["kind"] == schema.REGION

    from kairos.core.events import CausalRelation, Extraction

    extraction = Extraction(
        event_id=event.id,
        entities=["Port", "Factory Output"],
        relations=[CausalRelation(cause="Port", effect="Factory Output",
                                  confidence=0.77)],
    )
    summary2 = ingest_extraction(registry.graph, event, extraction)
    assert summary2["relations"] == 1
    edge = registry.graph.get_node(schema.entity_id("factory output"))
    assert edge is not None


def test_temporal_memory_updates():
    from kairos.graph.temporal import TemporalMemory

    tm = TemporalMemory(dim=16)
    assert not tm.seen("ent:a")
    tm.observe("ent:a", ts=1)
    tm.observe_edge("ent:a", "ent:b", schema.CAUSES, ts=2)
    assert tm.seen("ent:a") and tm.seen("ent:b")
    vec_a = tm.embedding("ent:a")
    assert len(vec_a) == 16
    # self-similarity is maximal; candidates rank by link score
    assert tm.link_score("ent:b", "ent:b") >= tm.link_score("ent:a", "ent:b") - 1e-6
    cands = tm.top_candidates("ent:a", ["ent:b", "ent:c"])
    assert cands and {"id", "score"} <= set(cands[0])


def test_graphrag_retrieval(supply_chain_graph):
    from kairos.graph.graphrag import GraphRAG

    rag = GraphRAG(supply_chain_graph)
    sub = rag.retrieve(["semiconductor supply chain"], depth=2)
    assert sub["nodes"], "expected non-empty subgraph"


def test_counterfactual_weaken(supply_chain_graph):
    from kairos.prediction.digital_twin import DigitalTwin

    twin = DigitalTwin(supply_chain_graph, schema.entity_id("Taitung earthquake"),
                       runs=300, seed=5)
    result = twin.compare(weaken=(schema.entity_id("Kaohsiung Port"),
                                  schema.entity_id("semiconductor supply chain")),
                          factor=0.1, severity=1.0)
    # compare() wraps both runs plus deltas rather than returning a run itself
    base_top = {n["id"]: n["probability"] for n in result["baseline"]["nodes"]}
    weak_top = {n["id"]: n["probability"] for n in result["intervention"]["nodes"]}
    chip = schema.entity_id("automotive production")
    if chip in base_top:
        assert weak_top.get(chip, 0.0) < base_top[chip]


@pytest.mark.parametrize("depth", [0, 1])
def test_depth_clamps(depth):
    g = MemoryGraphStore()
    g.add_edge("x", "y", schema.CAUSES)
    assert isinstance(g.subgraph("x", depth=depth), dict)


def test_stats_shape(supply_chain_graph):
    stats = supply_chain_graph.stats()
    assert stats["nodes"] >= 5 and stats["edges"] >= 4
