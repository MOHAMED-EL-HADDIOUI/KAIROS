"""Agent-facing tools: hypothesis emission and sub-agent spawning."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from kairos.agents.runtime import RunContext, ToolSpec
from kairos.core.events import Hypothesis

if TYPE_CHECKING:
    from kairos.agents.runtime import Agent

__all__ = ["emit_hypothesis_tool", "spawn_subagent_tool"]

_MAX_DEPTH = 1  # spawned agents may not spawn further


def emit_hypothesis_tool() -> ToolSpec:
    """Collect a structured risk hypothesis into the current run."""

    def fn(args: dict, ctx: RunContext) -> dict:
        claim = str(args.get("claim", "")).strip()
        if not claim:
            return {"error": "claim is required"}

        def _clamp(v: float) -> float:
            return round(min(max(float(v), 0.0), 1.0), 3)

        hypothesis = Hypothesis(
            agent=ctx.agent,
            domain=str(args.get("domain") or ctx.domain),
            claim=claim[:500],
            confidence=_clamp(args.get("confidence", 0.5)),
            severity=_clamp(args.get("severity", 0.5)),
            event_ids=[str(e) for e in (args.get("event_ids") or [])][:10],
            evidence=[str(e)[:200] for e in (args.get("evidence") or [])][:6],
        )
        ctx.hypotheses.append(hypothesis)
        return {"hypothesis_id": hypothesis.id, "risk_score": hypothesis.risk_score}

    return ToolSpec(
        "emit_hypothesis",
        "Emit your structured risk hypothesis (claim + confidence + severity + "
        "supporting event ids/evidence). Call once your evidence is sufficient.",
        fn,
        {"claim": "one-sentence risk claim", "confidence": "0..1", "severity": "0..1",
         "event_ids": "ids of supporting events", "evidence": "short evidence snippets"},
        capability="hypothesis.emit",
    )


def spawn_subagent_tool(build: Callable[[str], Agent | None]) -> ToolSpec:
    """Run another registered specialist on the same events.

    ``build(name)`` is provided by the agent layer and returns a fresh agent
    whose toolkit has spawning removed, so delegation is exactly one level
    deep by construction.
    """

    def fn(args: dict, ctx: RunContext) -> dict:
        if ctx.depth >= _MAX_DEPTH:
            return {"error": "spawn depth exceeded; sub-agents cannot spawn"}
        name = str(args.get("agent", "")).strip().lower()
        agent = build(name)
        if agent is None:
            return {"error": f"unknown agent {name!r}"}
        sub_ctx_task = str(args.get("task") or "") or None
        run = agent.run(ctx.events, task=sub_ctx_task)
        # keep the parent's trace self-contained but merge findings upward
        for h in run.hypotheses:
            ctx.hypotheses.append(h)
        return {
            "agent": name,
            "steps": run.steps,
            "final": (run.final or "")[:200],
            "hypotheses": [h.claim[:120] for h in run.hypotheses],
        }

    return ToolSpec(
        "spawn_subagent",
        "Delegate a sub-analysis to another specialist agent on the same events.",
        fn,
        {"agent": "specialist name to spawn", "task": "optional focused task"},
        capability="agent.spawn",
    )
