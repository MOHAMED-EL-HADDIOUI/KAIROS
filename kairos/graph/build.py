"""Graph-build glue: turn one understood event into graph writes.

``ingest_extraction`` is the single place where the understanding layer
meets the graph layer: it upserts the structural skeleton (event -> region,
event -> entities) plus the extracted causal edges, with stable ids from
:mod:`kairos.graph.schema` so repeated observations merge instead of
duplicating.
"""

from __future__ import annotations

from typing import Any

from kairos.core.events import Event, Extraction
from kairos.core.interfaces import GraphStore
from kairos.graph import schema


def ingest_extraction(
    store: GraphStore, event: Event, extraction: Extraction | None = None
) -> dict:
    """Upsert the subgraph for one event; returns a write summary.

    Works with or without an ``extraction`` — bare events still land their
    structural edges (region + pre-attached entities) so downstream queries
    always have something to traverse.
    """
    region_name = event.region_key()
    region = schema.region_id(region_name)
    store.add_node(region, schema.REGION, name=schema.normalize_name(region_name))

    ev = schema.event_node_id(event.id)
    attrs: dict[str, Any] = {
        "title": event.title,
        "source": event.source.value,
        "modality": event.modality.value,
        "severity": float(event.severity),
        "ts": schema.to_ts(event.ts),
    }
    if event.url:
        attrs["url"] = event.url
    store.add_node(ev, schema.EVENT, **attrs)
    store.add_edge(
        ev,
        region,
        schema.LOCATED_IN,
        ts=event.ts,
        confidence=schema.confidence_for(schema.LOCATED_IN),
        evidence_event=event.id,
    )

    entities = extraction.entities if extraction else list(event.entities)
    for name in entities:
        eid = schema.entity_id(name)
        store.add_node(eid, schema.ENTITY, name=schema.normalize_name(name))
        store.add_edge(
            ev,
            eid,
            schema.MENTIONS,
            ts=event.ts,
            confidence=schema.confidence_for(schema.MENTIONS),
            evidence_event=event.id,
        )

    relations = 0
    if extraction:
        for rel in extraction.relations:
            cause = schema.entity_id(rel.cause)
            effect = schema.entity_id(rel.effect)
            if cause == effect:
                continue  # self-loops carry no causal information
            for eid, name in ((cause, rel.cause), (effect, rel.effect)):
                store.add_node(eid, schema.ENTITY, name=schema.normalize_name(name))
            store.add_edge(
                cause,
                effect,
                schema.CAUSES,
                ts=rel.ts,
                confidence=min(max(float(rel.confidence), 0.0), 1.0),
                evidence_event=rel.evidence_event or event.id,
            )
            relations += 1

    return {
        "event": ev,
        "region": region,
        "entities": len(entities),
        "relations": relations,
    }


__all__ = ["ingest_extraction"]
