"""The four domain specialists plus factory helpers."""

from __future__ import annotations

from kairos.agents.runtime import Agent
from kairos.agents.specialists.climate import make_climate
from kairos.agents.specialists.economic import make_economic
from kairos.agents.specialists.geopolitical import make_geopolitical
from kairos.agents.specialists.health import make_health
from kairos.core.interfaces import GraphStore, LLMClient, MemoryStore

__all__ = [
    "SPECIALIST_FACTORIES",
    "build_all",
    "make_climate",
    "make_economic",
    "make_geopolitical",
    "make_health",
]

SPECIALIST_FACTORIES = {
    "geopolitical": make_geopolitical,
    "economic": make_economic,
    "climate": make_climate,
    "health": make_health,
}


def build_all(llm: LLMClient, graph: GraphStore, memory: MemoryStore) -> dict[str, Agent]:
    """Instantiate every specialist against the given backends."""
    return {name: factory(llm, graph, memory) for name, factory in SPECIALIST_FACTORIES.items()}
