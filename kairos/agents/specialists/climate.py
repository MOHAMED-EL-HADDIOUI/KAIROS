"""Climate & environment specialist: natural hazards and their cascades."""

from __future__ import annotations

from kairos.agents.specialists.base import specialist_agent
from kairos.core.interfaces import GraphStore, LLMClient, MemoryStore

__all__ = ["make_climate"]

FOCUS = (
    "Earthquakes, typhoons and storms, floods, droughts, heatwaves, wildfires and "
    "tsunamis. Assess direct damage, infrastructure knock-on effects (ports, power, "
    "water, agriculture) and the likelihood of humanitarian or economic cascades."
)


def make_climate(llm: LLMClient, graph: GraphStore, memory: MemoryStore, **kw) -> object:
    return specialist_agent("climate", "Climate & Environment", FOCUS, llm, graph, memory, **kw)
