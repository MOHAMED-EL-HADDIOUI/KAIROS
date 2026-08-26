"""Health & outbreak specialist: epidemics, health-system stress."""

from __future__ import annotations

from kairos.agents.specialists.base import specialist_agent
from kairos.core.interfaces import GraphStore, LLMClient, MemoryStore

__all__ = ["make_health"]

FOCUS = (
    "Disease outbreaks and epidemic acceleration, health-system overload, vaccine "
    "and pharmaceutical supply constraints, and environmental health hazards. Track "
    "transmission risk across connected regions and the interaction with displaced "
    "populations or degraded infrastructure."
)


def make_health(llm: LLMClient, graph: GraphStore, memory: MemoryStore, **kw) -> object:
    return specialist_agent("health", "Health & Outbreak", FOCUS, llm, graph, memory, **kw)
