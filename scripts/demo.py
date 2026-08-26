"""KAIROS end-to-end demo: one synthetic crisis, the full platform spine.

Run::

    python scripts/demo.py [--runs 2000] [--webhook http://host/hook]

Stages: ingest -> enrich -> knowledge graph -> agent swarm -> Monte Carlo
cascade -> counterfactual twin -> alerting -> status. Memory backend only;
no services required.
"""

from __future__ import annotations

import argparse
import json
import time

from kairos.config import Backend, Settings, override_settings
from kairos.core.events import Event, GeoPoint, SourceType
from kairos.core.registry import Registry
from kairos.graph import schema
from kairos.orchestrator import Orchestrator
from kairos.prediction.digital_twin import DigitalTwin


def _stage(idx: int, title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n  [{idx}/7] {title}\n{line}")


SCENARIO = [
    Event(
        source=SourceType.USGS,
        title="M6.8 earthquake strikes Taitung County, Taiwan",
        text=(
            "A magnitude 6.8 earthquake hit Taitung County near Kaohsiung Port. "
            "Initial reports describe container crane damage and a suspension of "
            "harbor operations."
        ),
        geo=GeoPoint(lat=22.9, lon=121.1, region="TW"),
        entities=["Taitung earthquake", "Kaohsiung Port"],
        severity=0.9,
    ),
    Event(
        source=SourceType.RSS,
        title="Kaohsiung Port closes terminals after quake damage",
        text=(
            "Port authorities closed two container terminals. Shipping lines warn "
            "of delays across the semiconductor supply chain as cargo is rerouted."
        ),
        geo=GeoPoint(lat=22.6, lon=120.3, region="TW"),
        entities=["Kaohsiung Port", "semiconductor supply chain"],
        severity=0.8,
    ),
    Event(
        source=SourceType.GDELT,
        title="Chip buyers brace for shortage after Taiwan quake",
        text=(
            "Automotive production planners report chip allocation stress; "
            "electronics exporters activate contingency sourcing."
        ),
        geo=GeoPoint(region="GLOBAL"),
        entities=["semiconductor supply chain", "automotive production"],
        severity=0.75,
    ),
]


def _seed_prior_knowledge(graph) -> None:
    """Domain priors: quake -> port -> chips -> autos causal chain."""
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=2000,
                        help="Monte Carlo runs per cascade")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--webhook", default=None,
                        help="optional POST target for fired alerts")
    args = parser.parse_args()

    settings = Settings.from_env()
    if settings.backend is not Backend.MEMORY:
        print(f"note: overriding KAIROS_BACKEND={settings.backend.value} "
              "-> memory (demo is self-contained)")
        settings.backend = Backend.MEMORY
    override_settings(settings)

    t0 = time.perf_counter()
    registry = Registry.from_settings(settings)
    try:
        orch = Orchestrator(registry=registry, auto_alerts=True)
        if args.webhook:
            orch.alerts.webhooks.register(args.webhook)
        _seed_prior_knowledge(registry.graph)

        _stage(1, "INGEST — streaming three crisis events through the spine")
        results = []
        for event in SCENARIO:
            result = orch.process(event)
            results.append(result)
            print(f"  + [{event.source.value:6s}] {event.title[:58]}")
            anomaly = result.anomaly_score
            score_txt = (f"{anomaly['score_norm']:.2f}"
                         if isinstance(anomaly, dict) else str(anomaly))
            print(f"      id={result.event_id} anomaly_norm={score_txt} "
                  f"graph={result.graph_writes}")

        _stage(2, "UNDERSTANDING — MockLLM extraction replay for event #1")
        extraction = orch.understanding.process(SCENARIO[0])
        print(json.dumps({
            "entities": extraction.entities,
            "keywords": extraction.keywords,
            "sentiment": extraction.sentiment,
            "summary": extraction.summary,
        }, indent=2)[:600])

        _stage(3, "KNOWLEDGE GRAPH — causal paths rooted at the quake")
        quake = schema.entity_id("Taitung earthquake")
        for path in registry.graph.causal_paths(quake, max_depth=4):
            chain = " -> ".join(node.replace("ent:", "") for node in path)
            print(f"  {chain}")
        stats = registry.graph.stats()
        print(f"\n  nodes={stats['nodes']} edges={stats['edges']}")

        triggered = [r for r in results if r.triggered_assessment]

        _stage(4, "AGENT SWARM — specialists dispatched by the RL meta-agent")
        assessment_id = triggered[-1].assessment_id
        blob = registry.memory.get(f"assessment:{assessment_id}")
        for hyp in blob["hypotheses"]:
            print(f"  * [{hyp['domain']:12s}] conf={hyp['confidence']:.2f} "
                  f"sev={hyp['severity']:.2f}  {hyp['claim'][:64]}")
        print(f"\n  merged risk_score={blob['risk_score']}")
        print(f"  summary: {blob['summary'][:160]}")

        _stage(5, f"MONTE CARLO — cascade from the quake ({args.runs} runs)")
        showcase = orch.simulator.simulate(
            [schema.entity_id("Taitung earthquake")],
            severity={schema.entity_id("Taitung earthquake"): 1.0},
        )
        print(f"  backend={showcase['backend']} "
              f"mean_total_impact={showcase.get('mean_total_impact', 0):.3f} "
              f"affected={showcase.get('mean_affected_nodes', 0):.2f}")
        for eff in showcase["nodes"][:8]:
            bar = "#" * int(round(eff["probability"] * 30))
            depth = eff["min_depth"]
            print(f"  d{depth} {eff['id'].replace('ent:', '')[:38]:40s} "
                  f"p={eff['probability']:.2f} impact={eff['mean_impact']:.2f} {bar}")

        _stage(6, "DIGITAL TWIN — what if the port->chips edge were weaker?")
        twin = DigitalTwin(
            registry.graph,
            schema.entity_id("Taitung earthquake"),
            depth=4,
            runs=min(args.runs, 1000),
            seed=args.seed,
        )
        cmp_result = twin.compare(
            weaken=(schema.entity_id("kaohsiung port"),
                    schema.entity_id("semiconductor supply chain")),
            factor=0.15,
        )
        print(f"  delta mean total impact : {cmp_result['delta_mean_total_impact']}")
        print(f"  delta mean affected     : {cmp_result['delta_mean_affected_nodes']}")
        top_deltas = list(cmp_result["node_deltas"].items())[:5]
        for node_id, delta in top_deltas:
            print(f"    {node_id[:44]:46s} Δp={delta:+.4f}")

        _stage(7, "ALERTS — systemic-risk alert state")
        alerts = orch.alerts.list_alerts(limit=5)
        if not alerts:
            print("  no alerts crossed the threshold this run")
        for alert in alerts:
            print(f"  ! [{alert['level'].upper():8s}] score={alert['risk_score']:.2f} "
                  f"{alert['title'][:60]}")

        elapsed = time.perf_counter() - t0
        print(f"\ndemo complete in {elapsed:.1f}s — assessments="
              f"{len(registry.memory.keys('assessment:'))} alerts={len(alerts)}")
        return 0
    finally:
        registry.close()


if __name__ == "__main__":
    raise SystemExit(main())
