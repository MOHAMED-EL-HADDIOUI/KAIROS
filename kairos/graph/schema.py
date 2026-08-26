"""Graph vocabulary: node kinds, edge kinds, id conventions, edge semantics.

Edge semantics
--------------
``CAUSES``      directed causal link; carries ``confidence`` + ``evidence_event``.
``AFFECTS``     directed influence, weaker commitment than ``CAUSES``.
``CORRELATES``  co-occurrence; stored directed but semantically symmetric
                (query with ``direction="both"``).
``LOCATED_IN``  Event/Entity -> Region (structural, confidence 1.0).
``MENTIONS``    Event -> Entity (structural, confidence 1.0).

Every edge may additionally carry:

* ``confidence``      float in [0, 1]
* ``ts``              observation time, epoch seconds (see :func:`to_ts`)
* ``window``          validity window, e.g. ``{"start": ..., "end": ...}``
* ``evidence_event``  id of the Event node the edge was extracted from
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

# --- node kinds ------------------------------------------------------------ #
ENTITY = "ENTITY"
EVENT = "EVENT"
REGION = "REGION"
#: marker for nodes auto-created as edge endpoints by a store
UNKNOWN = "UNKNOWN"
NODE_KINDS = frozenset({ENTITY, EVENT, REGION})

# --- edge kinds ------------------------------------------------------------ #
CAUSES = "CAUSES"
AFFECTS = "AFFECTS"
CORRELATES = "CORRELATES"
LOCATED_IN = "LOCATED_IN"
MENTIONS = "MENTIONS"
EDGE_KINDS = frozenset({CAUSES, AFFECTS, CORRELATES, LOCATED_IN, MENTIONS})

#: edge kinds traversed by causal path queries and cascade simulation
CAUSAL_EDGE_KINDS = frozenset({CAUSES, AFFECTS})

_STRUCTURAL = frozenset({LOCATED_IN, MENTIONS})

_WS = re.compile(r"\s+")


def normalize_name(name: str) -> str:
    """Canonical spelling of a name: trimmed, whitespace collapsed."""
    return _WS.sub(" ", str(name).strip())


def entity_id(name: str) -> str:
    """Namespaced, case-insensitive node id for an entity."""
    return f"ent:{normalize_name(name).lower()}"


def region_id(region: str) -> str:
    """Namespaced, upper-case node id for a region."""
    return f"reg:{normalize_name(region).upper()}"


def event_node_id(event_id: str) -> str:
    """Event nodes are keyed by their pipeline id (already unique)."""
    return event_id


def confidence_for(kind: str) -> float:
    """Structural edges are certain; extracted edges start at 0.5."""
    return 1.0 if kind in _STRUCTURAL else 0.5


def to_ts(ts: Any) -> Any:
    """Normalise a timestamp to epoch seconds (sortable, Neo4j-friendly)."""
    if ts is None:
        return None
    if isinstance(ts, bool):
        return None
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, dt.datetime):
        return ts.timestamp()
    return str(ts)


__all__ = [
    "ENTITY",
    "EVENT",
    "REGION",
    "UNKNOWN",
    "NODE_KINDS",
    "CAUSES",
    "AFFECTS",
    "CORRELATES",
    "LOCATED_IN",
    "MENTIONS",
    "EDGE_KINDS",
    "CAUSAL_EDGE_KINDS",
    "normalize_name",
    "entity_id",
    "region_id",
    "event_node_id",
    "confidence_for",
    "to_ts",
]
