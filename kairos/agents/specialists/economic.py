"""Economic specialist: markets, supply chains, commodities, sovereign risk."""

from __future__ import annotations

from kairos.agents.specialists.base import specialist_agent
from kairos.core.interfaces import GraphStore, LLMClient, MemoryStore

__all__ = ["make_economic"]

FOCUS = (
    "Supply-chain disruption, commodity and energy price shocks, inflation and "
    "currency stress, sovereign and corporate default risk, and trade-flow "
    "interruptions. Quantify second-order exposure: which sectors and regions "
    "depend on the affected node."
)


def make_economic(llm: LLMClient, graph: GraphStore, memory: MemoryStore, **kw) -> object:
    return specialist_agent("economic", "Economic", FOCUS, llm, graph, memory, **kw)
