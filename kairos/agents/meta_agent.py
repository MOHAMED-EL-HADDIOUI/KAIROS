"""Meta-agent: RL-guided dispatch of specialists + hypothesis fusion.

The meta-agent is the swarm's conductor. Given a batch of events it

1. builds a context feature vector and asks its dispatch policy (heuristic
   by default, bandit / contextual / PPO checkpoints from ``kairos.rl``
   when trained) which specialists to spin up;
2. runs each chosen specialist's ReAct loop and collects their hypotheses;
3. persists every hypothesis to shared memory;
4. fuses them into a unified :class:`~kairos.core.events.RiskAssessment`
   via the LLM's meta-agent merge protocol (deterministic offline with the
   MockLLM).

Cascade simulation is intentionally *not* done here — the orchestrator runs
the Monte Carlo engine and attaches the effects to the assessment.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from kairos.agents.runtime import Agent, AgentRun
from kairos.agents.specialists import build_all
from kairos.core.events import AgentTrace, Event, Hypothesis, RiskAssessment
from kairos.core.interfaces import GraphStore, LLMClient, MemoryStore
from kairos.core.registry import Registry
from kairos.rl.policy import DispatchPolicy, HeuristicPolicy, context_features

__all__ = ["MetaAgent"]

_MERGE_SYSTEM = (
    "You are the KAIROS meta-agent. Fuse the specialist hypotheses below into "
    "one unified risk assessment: identify convergent and conflicting claims, "
    "weigh confidence and severity, and output JSON with keys 'summary', "
    "'risk_score' (0..1), and 'recommended_actions' (list of short strings)."
)


class MetaAgent:
    """Dispatch → run specialists → merge → RiskAssessment."""

    def __init__(
        self,
        registry: Registry | None = None,
        *,
        llm: LLMClient | None = None,
        graph: GraphStore | None = None,
        memory: MemoryStore | None = None,
        specialists: dict[str, Agent] | None = None,
        policy: DispatchPolicy | None = None,
        max_specialists: int = 3,
    ) -> None:
        if registry is not None:
            llm, graph, memory = registry.llm, registry.graph, registry.memory
        if llm is None or graph is None or memory is None:
            raise ValueError("provide a registry, or llm + graph + memory")
        self.llm, self.graph, self.memory = llm, graph, memory
        self.specialists = specialists or build_all(llm, graph, memory)
        if not self.specialists:
            raise ValueError("at least one specialist is required")
        self.max_specialists = max(1, int(max_specialists))
        actions = sorted(self.specialists)
        if policy is not None and sorted(getattr(policy, "actions", [])) != actions:
            policy = None  # checkpoint trained for a different swarm; degrade safely
        self.policy: DispatchPolicy = policy or HeuristicPolicy(actions)
        self.last_runs: dict[str, AgentRun] = {}
        self.traces: list[AgentTrace] = []

    # -- dispatch ----------------------------------------------------------- #
    def dispatch(self, events: Sequence[Event]) -> list[str]:
        features = context_features(events, actions=self.policy.actions)
        return self.policy.choose(features, k=self.max_specialists)

    # -- assessment -------------------------------------------------------- #
    def assess(
        self,
        events: Sequence[Event | dict],
        scenario: str | None = None,
        trigger_event_id: str | None = None,
    ) -> RiskAssessment:
        """Run the full dispatch → analyse → merge pipeline over ``events``."""
        evs = [e if isinstance(e, Event) else Event.model_validate(e) for e in events]
        if not evs:
            raise ValueError("at least one event is required")
        chosen = self.dispatch(evs)

        hypotheses: list[Hypothesis] = []
        runs: dict[str, AgentRun] = {}
        traces: list[AgentTrace] = []
        for name in chosen:
            run = self.specialists[name].run(evs)
            runs[name] = run
            traces.extend(run.traces)
            hypotheses.extend(run.hypotheses)
        self.last_runs, self.traces = runs, traces

        for h in hypotheses:
            self.memory.append("hypotheses", h.model_dump(mode="json"))

        merged = self._merge(hypotheses)
        fallback_score = max((h.risk_score for h in hypotheses), default=0.1)
        assessment = RiskAssessment(
            scenario=scenario or (f"scenario:{trigger_event_id}" if trigger_event_id
                                  else "scenario:adhoc"),
            trigger_event_id=trigger_event_id,
            risk_score=float(min(max(merged.get("risk_score", fallback_score), 0.0), 1.0)),
            hypotheses=hypotheses,
            summary=str(merged.get("summary", ""))[:1000],
            recommended_actions=[str(a)[:200] for a in merged.get("recommended_actions", [])][:8],
        )
        self.memory.set(f"assessment:{assessment.id}", assessment.model_dump(mode="json"))
        self.memory.append("assessments", assessment.id)
        return assessment

    # -- fusion -------------------------------------------------------------- #
    def _merge(self, hypotheses: list[Hypothesis]) -> dict:
        """LLM fusion with a deterministic fallback when the call fails."""
        payload = [h.model_dump(mode="json") for h in hypotheses]
        try:
            merged = self.llm.complete_json(
                _MERGE_SYSTEM,
                "Merge these specialist hypotheses into a unified assessment.\n\n"
                f"HYPOTHESES:\n{json.dumps(payload, default=str)}",
            )
            if isinstance(merged, dict) and merged:
                return merged
        except Exception:  # provider failure must not kill the pipeline
            pass
        if not hypotheses:
            return {"summary": "No specialist hypotheses available.", "risk_score": 0.1,
                    "recommended_actions": ["Continue monitoring"]}
        top = max(hypotheses, key=lambda h: h.risk_score)
        return {
            "summary": f"Fallback merge: dominant hypothesis from {top.agent} — {top.claim}",
            "risk_score": top.risk_score,
            "recommended_actions": [f"Validate: {top.claim[:120]}"],
        }
