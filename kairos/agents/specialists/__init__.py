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

#: Capabilities stripped from the assessment swarm by default. Tightening
#: this list is the standard fix for "the LLM can mutate shared state"
#: prompt-injection outcomes.
ASSESS_DENIED_CAPABILITIES: frozenset[str] = frozenset({"memory.write", "agent.spawn"})

SPECIALIST_FACTORIES = {
    "geopolitical": make_geopolitical,
    "economic": make_economic,
    "climate": make_climate,
    "health": make_health,
}


def build_all(
    llm: LLMClient,
    graph: GraphStore,
    memory: MemoryStore,
    *,
    denied_capabilities: frozenset[str] = ASSESS_DENIED_CAPABILITIES,
) -> dict[str, Agent]:
    """Instantiate every specialist against the given backends."""
    return {
        name: factory(
            llm, graph, memory, denied_capabilities=denied_capabilities
        )
        for name, factory in SPECIALIST_FACTORIES.items()
    }
