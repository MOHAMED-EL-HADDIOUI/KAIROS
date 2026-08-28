"""Shared builder for the domain specialist agents."""

from __future__ import annotations

from kairos.agents.runtime import Agent, ToolRegistry
from kairos.agents.tools import (
    causal_paths_tool,
    emit_hypothesis_tool,
    graph_query_tool,
    memory_read_tool,
    memory_write_tool,
    web_search_tool,
)
from kairos.core.interfaces import GraphStore, LLMClient, MemoryStore

__all__ = ["specialist_agent", "specialist_system"]

_PROTOCOL = """
PROTOCOL — respond with ONLY one JSON object per step:
  {"thought": "...", "action": {"tool": "<tool>", "args": {...}}}
  {"thought": "...", "final": "..."}            # when analysis is complete

WORK METHOD:
1. Query the knowledge graph (graph_query / causal_paths) for context on the
   entities named in the events — especially outgoing CAUSES/AFFECTS paths.
2. Record intermediate findings to shared memory (memory_write).
3. Corroborate with web_search when graph context is thin.
4. Emit exactly ONE hypothesis via emit_hypothesis with calibrated confidence
   and severity, then finish with a final summary.
"""


def specialist_system(domain: str, title: str, focus: str) -> str:
    """System prompt for a specialist.

    The ``Domain: <domain>`` line is load-bearing: the offline MockLLM routes
    on it, and real providers use it as their role anchor.
    """
    return (
        f"You are KAIROS' {title} specialist agent.\n"
        f"Domain: {domain}\n"
        f"Focus: {focus}\n"
        f"{_PROTOCOL}"
    )


def specialist_agent(
    domain: str,
    title: str,
    focus: str,
    llm: LLMClient,
    graph: GraphStore,
    memory: MemoryStore,
    *,
    max_steps: int = 6,
    extra_tools: tuple = (),
    denied_capabilities: frozenset[str] = frozenset(),
) -> Agent:
    """Assemble one specialist with the standard domain toolkit.

    ``denied_capabilities`` removes any tool whose ``capability`` is in the
    set. The orchestrator passes ``{"memory.write", "agent.spawn"}`` to
    the assessment agent so its LLM cannot mutate shared state or spawn
    sub-agents in a risk-evaluation context.
    """
    all_specs = [
        graph_query_tool(graph),
        causal_paths_tool(graph),
        memory_write_tool(memory),
        memory_read_tool(memory),
        web_search_tool(),
        emit_hypothesis_tool(),
        *extra_tools,
    ]
    if denied_capabilities:
        all_specs = [s for s in all_specs if s.capability not in denied_capabilities]
    tools = ToolRegistry(all_specs)
    return Agent(
        name=f"{domain}-specialist",
        domain=domain,
        system=specialist_system(domain, title, focus),
        llm=llm,
        tools=tools,
        max_steps=max_steps,
    )
