"""End-to-end wiring: ingest → understand → graph → agents → simulate → alert.

The :class:`Orchestrator` is the platform's synchronous spine. For one event,
:meth:`Orchestrator.process` runs the full enrichment pipeline:

1. the understanding layer extracts entities/relations and an embedding;
2. the embedding lands in the vector store, the causal skeleton (region,
   mentions, extracted CAUSES edges) lands in the knowledge graph;
3. the event severity feeds a per-region anomaly detector;
4. events at or above ``trigger_severity`` fan out to the agent swarm —
   the meta-agent dispatches specialists via its RL policy, merges their
   hypotheses into a :class:`~kairos.core.events.RiskAssessment`, whose top
   entities seed a Monte Carlo cascade simulation; combined risk raises
   alerts through :class:`~kairos.api.alerts.AlertEngine`.

The standalone streaming worker (:mod:`kairos.streaming.processor`) covers
the Kafka-consumer deployment mode; this module is the request-path pipeline
shared by the API, the demo script, and tests.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field

from kairos.api.alerts import AlertEngine
from kairos.config import get_settings
from kairos.core.events import CascadeEffect, Event, RiskAssessment
from kairos.core.registry import Registry
from kairos.graph import schema
from kairos.graph.build import ingest_extraction
from kairos.prediction.anomaly import AnomalyDetector
from kairos.prediction.cascade import CascadeSimulator
from kairos.understanding.facade import UnderstandingLayer

log = logging.getLogger("kairos.orchestrator")

#: topics the orchestrator publishes to
ENRICHED_TOPIC = "enriched.events"
ASSESSMENTS_TOPIC = "risk.assessments"

__all__ = ["ENRICHED_TOPIC", "ASSESSMENTS_TOPIC", "IngestResult", "Orchestrator"]


@dataclass
class IngestResult:
    """Outcome of running one event through the pipeline."""

    event_id: str
    enriched: bool
    embedded: bool
    graph_writes: dict = field(default_factory=dict)
    anomaly_score: dict | None = None
    triggered_assessment: bool = False
    assessment_id: str | None = None

    def model_dump(self) -> dict:  # noqa: A003 - mirrors pydantic naming for the API
        return {
            "event_id": self.event_id,
            "enriched": self.enriched,
            "embedded": self.embedded,
            "graph_writes": self.graph_writes,
            "anomaly_score": self.anomaly_score,
            "triggered_assessment": self.triggered_assessment,
            "assessment_id": self.assessment_id,
        }


class Orchestrator:
    """Wires every layer behind one object; owns no business logic itself."""

    def __init__(
        self,
        registry: Registry | None = None,
        *,
        meta=None,
        simulator: CascadeSimulator | None = None,
        anomaly: AnomalyDetector | None = None,
        alerts: AlertEngine | None = None,
        trigger_severity: float | None = None,
        auto_assess: bool = True,
        auto_alerts: bool = True,
    ) -> None:
        settings = registry.settings if registry is not None else get_settings()
        self.settings = settings
        self.registry = registry or Registry.from_settings(settings)
        self.understanding = UnderstandingLayer(self.registry.llm, dim=settings.vector_dim)
        self.meta = meta or _default_meta(self.registry)
        self.simulator = simulator or CascadeSimulator(
            self.registry.graph,
            runs=settings.monte_carlo_runs,
            max_depth=settings.cascade_max_depth,
            seed=settings.seed,
        )
        self.anomaly = anomaly or AnomalyDetector(window=settings.anomaly_window, seed=settings.seed)
        self.alerts = alerts or AlertEngine(self.registry.memory)
        default_trigger = max(0.5, float(settings.alert_threshold))
        self.trigger_severity = float(
            trigger_severity if trigger_severity is not None else default_trigger
        )
        self.auto_assess = bool(auto_assess)
        self.auto_alerts = bool(auto_alerts)
        #: most recent cascade simulation result (raw dict from the engine)
        self.last_simulation: dict | None = None
        self.processed: list[str] = []
        self._seen: OrderedDict[str, None] = OrderedDict()  # dedupe across cycles

    # ------------------------------------------------------------------ #
    # single-event pipeline
    # ------------------------------------------------------------------ #
    def process(self, event: Event | dict, *, force_assess: bool | None = None) -> IngestResult:
        """Enrich → embed → graph-write → anomaly-observe one event.

        Returns an :class:`IngestResult`; when ``auto_assess`` is on and the
        event clears ``trigger_severity``, also runs :meth:`assess`. Pass
        ``force_assess`` to override the trigger decision per call
        (``True`` always assess, ``False`` never).
        """
        if not isinstance(event, Event):
            event = Event.model_validate(event)

        duplicated = event.id in self._seen
        self._seen[event.id] = None
        while len(self._seen) > 10_000:  # bounded memory for long-running loops
            self._seen.popitem(last=False)

        extraction = self.understanding.process(event)
        writes: dict = {}
        if not duplicated:
            writes = ingest_extraction(self.registry.graph, event, extraction)
            try:
                self.registry.broker.publish(ENRICHED_TOPIC, event)
            except Exception:  # noqa: BLE001 - broker outage must not drop the event
                log.warning("broker publish failed for %s", event.id, exc_info=True)

        embedded = False
        if event.embedding:
            try:
                self.registry.vectors.upsert(
                    id=event.id,
                    vector=list(event.embedding),
                    metadata={
                        "title": event.title[:200],
                        "region": event.region_key(),
                        "severity": float(event.severity),
                        "ts": schema.to_ts(event.ts),
                    },
                )
                embedded = True
            except Exception:  # noqa: BLE001
                log.warning("vector upsert failed for %s", event.id, exc_info=True)

        anomaly_info: dict | None = None
        try:
            anomaly_info = self.anomaly.observe(
                event.region_key().lower(), float(event.severity), ts=schema.to_ts(event.ts)
            )
        except Exception:  # noqa: BLE001 - anomaly scoring is best-effort
            log.debug("anomaly observe failed for %s", event.id, exc_info=True)

        triggered = (
            self.auto_assess
            and not duplicated
            and float(event.severity) >= self.trigger_severity
        )
        if force_assess is not None:
            triggered = bool(force_assess) and not duplicated
        result = IngestResult(
            event_id=event.id,
            enriched=bool(writes),
            embedded=embedded,
            graph_writes=writes,
            anomaly_score=anomaly_info,
        )
        self.processed.append(event.id)
        if triggered:
            assessment = self.assess(
                [event], scenario=f"scenario:{event.id}", trigger_event_id=event.id
            )
            result.triggered_assessment = True
            result.assessment_id = assessment.id
        return result

    def process_batch(self, events: list[Event | dict]) -> list[IngestResult]:
        return [self.process(e) for e in events]

    # ------------------------------------------------------------------ #
    # assessment pipeline
    # ------------------------------------------------------------------ #
    def assess(
        self,
        events: list[Event | dict],
        scenario: str | None = None,
        trigger_event_id: str | None = None,
    ) -> RiskAssessment:
        """Agent swarm → cascade simulation → alerting for one scenario."""
        models = [e if isinstance(e, Event) else Event.model_validate(e) for e in events]
        assessment = self.meta.assess(models, scenario=scenario, trigger_event_id=trigger_event_id)
        assessment.cascade_effects = self._simulate_cascade(models)

        from kairos.api.metrics import METRICS

        METRICS.inc("kairos_assessments_total")
        # meta.assess persisted the blob before simulation ran — refresh it so
        # readers of ``assessment:<id>`` see the completed record
        try:
            self.registry.memory.set(
                f"assessment:{assessment.id}", assessment.model_dump(mode="json")
            )
        except Exception:  # noqa: BLE001
            log.debug("assessment re-persist failed", exc_info=True)

        try:
            self.registry.broker.publish(ASSESSMENTS_TOPIC, models[0] if models else Event())
        except Exception:  # noqa: BLE001
            log.debug("assessment publish skipped", exc_info=True)

        if self.auto_alerts:
            try:
                self.alerts.evaluate(assessment, region=_dominant_region(models))
            except Exception:  # noqa: BLE001 - alerting must never break assessing
                log.exception("alert evaluation failed for %s", assessment.id)
        return assessment

    def _simulate_cascade(self, events: list[Event]) -> list[CascadeEffect]:
        """Seed the Monte Carlo engine from the events' known graph nodes."""
        seeds: dict[str, float] = {}
        for event in events:
            sev = min(max(float(event.severity), 0.0), 1.0)
            ev_node = schema.event_node_id(event.id)
            if self.registry.graph.get_node(ev_node):
                seeds[ev_node] = max(seeds.get(ev_node, 0.0), sev)
            for name in event.entities:
                node = schema.entity_id(name)
                if self.registry.graph.get_node(node):
                    seeds[node] = max(seeds.get(node, 0.0), sev)
        if not seeds:
            self.last_simulation = None
            return []

        ordered = sorted(seeds)
        try:
            sim = self.simulator.simulate(ordered, severity={k: seeds[k] for k in ordered})
        except Exception:  # noqa: BLE001 - a failed simulation must not fail the assessment
            log.warning("cascade simulation failed", exc_info=True)
            self.last_simulation = None
            return []
        self.last_simulation = sim

        effects = [
            CascadeEffect(
                node=n["id"],
                order=int(n["min_depth"]) + 1,  # 1 = direct effect
                probability=float(n["probability"]),
                mean_impact=float(n["mean_impact"]),
                paths=int(round(float(n["probability"]) * sim["runs"])),
            )
            for n in sim["nodes"]
        ]
        effects.sort(key=lambda e: (-e.probability, -e.mean_impact, e.node))
        return effects[:50]

    # ------------------------------------------------------------------ #
    # ingestion cycle (pull mode over the source adapters)
    # ------------------------------------------------------------------ #
    def cycle(self, synthetic: bool = True, max_events: int | None = None) -> dict:
        """Pull one round of fresh events from the sources and run them.

        ``synthetic=True`` uses the offline social/news simulator so the full
        loop runs without network access.
        """
        if getattr(self, "_pipeline", None) is None:
            from kairos.ingestion.pipeline import IngestionPipeline
            from kairos.ingestion.sources import build_sources

            self._pipeline = IngestionPipeline(
                self.registry.broker, build_sources(synthetic=synthetic)
            )

        fresh = [e for e in self._pipeline.run_once() if e.id not in self._seen]
        if max_events is not None:
            fresh = fresh[: int(max_events)]
        results = self.process_batch(fresh)
        assessments = sum(1 for r in results if r.triggered_assessment)
        return {
            "ingested": len(results),
            "assessed": assessments,
            "alerts": len(self.alerts.items),
            "results": results,
        }

    # ------------------------------------------------------------------ #
    # read helpers (API surface)
    # ------------------------------------------------------------------ #
    def recent_events(self, limit: int = 50) -> list[dict]:
        try:
            history = self.registry.broker.history(ENRICHED_TOPIC)
        except Exception:  # noqa: BLE001
            return []
        return [e.model_dump(mode="json") for e in history[-int(limit):][::-1]]

    def status(self) -> dict:
        stats_fn = getattr(self.registry.graph, "stats", None)
        graph_stats = stats_fn() if callable(stats_fn) else {}
        return {
            "backend": self.registry.settings.backend.value,
            "llm": getattr(self.registry.llm, "name", "unknown"),
            "events_processed": len(self.processed),
            "assessments": len(_safe(lambda: self.registry.memory.keys("assessment:"), [])),
            "alerts": len(self.alerts.items),
            "vector_count": _safe(lambda: self.registry.vectors.count(), 0),
            "graph_nodes": graph_stats.get("nodes"),
            "graph_edges": graph_stats.get("edges"),
            "trigger_severity": self.trigger_severity,
            "last_simulation_backend": (self.last_simulation or {}).get("backend"),
        }


def _default_meta(registry: Registry):
    from kairos.agents import MetaAgent

    return MetaAgent(registry)


def _dominant_region(events: list[Event]) -> str | None:
    """Most frequent non-global region tag across the triggering events."""
    counts: dict[str, int] = {}
    for event in events:
        region = (event.geo.region if event.geo else None) or None
        if region and region != "GLOBAL":
            counts[region] = counts.get(region, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _safe(fn, default):
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return default
