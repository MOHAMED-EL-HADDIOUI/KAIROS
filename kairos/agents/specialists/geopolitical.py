"""Geopolitical specialist: state actors, conflict, sanctions, alliances."""

from __future__ import annotations

from kairos.agents.specialists.base import specialist_agent
from kairos.core.interfaces import GraphStore, LLMClient, MemoryStore

__all__ = ["make_geopolitical"]

FOCUS = (
    "Inter-state tension, conflict escalation, sanctions and embargoes, coups and "
    "political instability, treaty breakdowns, and strategic chokepoints. Trace how "
    "a triggering event can propagate through alliances, trade dependencies and "
    "military postures."
)


def make_geopolitical(llm: LLMClient, graph: GraphStore, memory: MemoryStore, **kw) -> object:
    return specialist_agent("geopolitical", "Geopolitical", FOCUS, llm, graph, memory, **kw)
