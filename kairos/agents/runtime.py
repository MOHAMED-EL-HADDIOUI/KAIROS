"""Agent runtime: ReAct loop, tool registry, and run records.

KAIROS ships its own deliberately small agent runtime instead of depending on
LangGraph/CrewAI: an :class:`Agent` is a system prompt + a
:class:`ToolRegistry`, executed as a JSON ReAct loop over any
:class:`~kairos.core.interfaces.LLMClient`. With the deterministic
:class:`~kairos.core.llm.MockLLM` the whole loop runs offline — the mock
speaks exactly the step protocol implemented here.

Protocol (one LLM call per step, JSON only)::

    {"thought": "...", "action": {"tool": "<name>", "args": {...}}}   -> act
    {"thought": "...", "final": "..."}                                 -> stop

Every step is recorded as an :class:`~kairos.core.events.AgentTrace` so the
dashboard can replay an agent's reasoning.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from kairos.core.events import AgentTrace, Event, Hypothesis
from kairos.core.interfaces import LLMClient

__all__ = ["Agent", "AgentRun", "RunContext", "ToolRegistry", "ToolSpec", "render_events"]

_MAX_OBSERVATION = 800


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@dataclass
class ToolSpec:
    """One callable tool: ``fn(args, ctx) -> Any`` plus prompt metadata."""

    name: str
    description: str
    fn: Callable[[dict[str, Any], RunContext], Any]
    schema: dict[str, str] = field(default_factory=dict)  # arg name -> hint
    #: Coarse capability tag used by :meth:`ToolRegistry.without` to gate
    #: the registry visible to an agent. ``"memory.read"`` /
    #: ``"memory.write"`` / ``"agent.spawn"`` are the well-known values.
    capability: str = "tool.generic"

    def render(self) -> str:
        args = ", ".join(f"{k}: {v}" for k, v in self.schema.items())
        return f"- {self.name}({args}): {self.description}"


class ToolRegistry:
    """Name-indexed collection of tools available to one agent."""

    def __init__(self, tools: Sequence[ToolSpec] = ()) -> None:
        self._tools: dict[str, ToolSpec] = {}
        for spec in tools:
            self.register(spec)

    def register(self, spec: ToolSpec) -> ToolRegistry:
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool name: {spec.name!r}")
        self._tools[spec.name] = spec
        return self

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [self._tools[n] for n in self.names()]

    def without(self, *names: str) -> ToolRegistry:
        """Shallow copy minus ``names`` (used to defang spawned sub-agents)."""
        return ToolRegistry([s for n, s in sorted(self._tools.items()) if n not in names])

    def render(self) -> str:
        return "\n".join(s.render() for s in self.specs())


# --------------------------------------------------------------------------- #
# Run records
# --------------------------------------------------------------------------- #
@dataclass
class RunContext:
    """Mutable per-run state handed to every tool invocation."""

    agent: str
    domain: str
    events: list[Event]
    hypotheses: list[Hypothesis]
    task: str = ""
    depth: int = 0  # spawn nesting level (guards against recursion)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRun:
    """Full record of one agent execution."""

    agent: str
    domain: str
    traces: list[AgentTrace] = field(default_factory=list)
    hypotheses: list[Hypothesis] = field(default_factory=list)
    final: str | None = None
    steps: int = 0
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "domain": self.domain,
            "steps": self.steps,
            "final": self.final,
            "error": self.error,
            "hypotheses": [h.model_dump(mode="json") for h in self.hypotheses],
            "traces": [t.model_dump(mode="json") for t in self.traces],
        }


def render_events(events: Sequence[Event], limit: int = 12) -> str:
    """Format events into the compact block the LLM step protocol parses."""
    lines = []
    for e in list(events)[:limit]:
        ents = ", ".join(e.entities[:6]) if e.entities else "n/a"
        title = (e.title or e.text or "untitled").replace("\n", " ")[:120]
        lines.append(
            f"- [{e.id}] {title} | entities: {ents} | "
            f"severity: {float(e.severity):.2f} | region: {e.region_key()}"
        )
    return "\n".join(lines)


def _parse_step(text: str) -> dict:
    """Parse one step's JSON answer; tolerant of fences and stray prose."""
    text = text.strip()
    try:
        out = json.loads(text)
        if isinstance(out, dict):
            return out
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            out = json.loads(fenced.group(1))
            if isinstance(out, dict):
                return out
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            out = json.loads(text[start : end + 1])
            if isinstance(out, dict):
                return out
        except json.JSONDecodeError:
            pass
    raise ValueError(f"agent returned no parseable JSON: {text[:200]!r}")


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
class Agent:
    """A specialist agent: system prompt + tools driven by a ReAct loop."""

    def __init__(
        self,
        name: str,
        domain: str,
        system: str,
        llm: LLMClient,
        tools: ToolRegistry,
        max_steps: int = 6,
    ) -> None:
        if max_steps < 2:
            raise ValueError("max_steps must be >= 2")
        self.name = name
        self.domain = domain
        # the MockLLM routes on 'domain: <x>' inside the system prompt; make
        # sure it is present exactly once even for hand-written prompts
        if not re.search(r"domain:\s*\w+", system, re.IGNORECASE):
            system = f"Domain: {domain}\n{system}"
        self.system = system
        self.llm = llm
        self.tools = tools
        self.max_steps = int(max_steps)

    # -- prompt assembly ------------------------------------------------------ #
    def _prompt(self, ctx: RunContext, step: int, history: list[str]) -> str:
        parts = [f"TASK: {ctx.task}", "", "EVENTS:", render_events(ctx.events)]
        if history:
            parts += ["", "HISTORY:", *history]
        parts += [
            "",
            f"[step {step}/{self.max_steps}]",
            'Respond with ONLY a JSON object: {"thought": str, "action": '
            '{"tool": str, "args": {...}}} to use a tool, or {"thought": str, '
            '"final": str} when done.',
        ]
        return "\n".join(parts)

    # -- execution -------------------------------------------------------------- #
    def run(self, events: Sequence[Event | dict], task: str | None = None) -> AgentRun:
        """Execute the ReAct loop over ``events`` and return the run record."""
        evs = [e if isinstance(e, Event) else Event.model_validate(e) for e in events]
        ctx = RunContext(
            agent=self.name,
            domain=self.domain,
            events=evs,
            hypotheses=[],
            task=task
            or (
                f"Analyse the events below for {self.domain} risk signals. Consult the "
                "knowledge graph, record findings to shared memory, and emit one "
                "structured hypothesis with emit_hypothesis before finishing."
            ),
        )
        run = AgentRun(agent=self.name, domain=self.domain, hypotheses=ctx.hypotheses)
        history: list[str] = []
        bad_steps = 0

        for step in range(1, self.max_steps + 1):
            run.steps = step
            prompt = self._prompt(ctx, step, history)
            try:
                answer = _parse_step(self.llm.complete(self.system, prompt, json_mode=True))
            except Exception as exc:  # provider or parse failure
                run.error = f"step {step}: {exc}"
                break
            thought = str(answer.get("thought", ""))[:500]

            if "final" in answer:
                run.final = str(answer["final"])
                run.traces.append(AgentTrace(agent=self.name, step=step, thought=thought,
                                             tool_result=run.final))
                break

            action = answer.get("action") or {}
            tool_name = str(action.get("tool", "")).strip()
            args = action.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            spec = self.tools.get(tool_name)
            try:
                if spec is None:
                    # Treat an LLM-injected tool name as a tool failure (not a
                    # hard exception that escapes the run) so the bad-step
                    # counter and the observation log both reflect what
                    # actually happened.
                    raise ValueError(
                        f"unknown tool {tool_name!r}; available: {self.tools.names()}"
                    )
                result = spec.fn(args, ctx)
                observation = json.dumps(result, default=str, ensure_ascii=False)
            except Exception as exc:  # tool failures are observations, not crashes
                observation = f"error: {tool_name} failed: {exc}"
                bad_steps += 1
            if len(observation) > _MAX_OBSERVATION:
                observation = observation[: _MAX_OBSERVATION] + "...[truncated]"

            run.traces.append(
                AgentTrace(agent=self.name, step=step, thought=thought, tool=tool_name,
                           tool_args=args, tool_result=observation)
            )
            history.append(
                f"step {step} thought: {thought}\naction: {tool_name} {json.dumps(args, default=str)}"
                f"\nobservation: {observation}"
            )
            if bad_steps >= 2:
                run.error = "aborted after two invalid steps"
                break

        return run
