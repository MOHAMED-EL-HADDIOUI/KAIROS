"""Event digital twin: snapshot a situation and run counterfactual rollouts.

A ``DigitalTwin`` freezes the causal neighbourhood of an event node (via the
graph store's ``subgraph``) into an isolated in-memory store, so "what if"
questions — remove a node, weaken an edge, amplify a seed — can be answered
without touching the live graph. Each rollout is a full Monte Carlo cascade
over the snapshot, and ``compare`` reports how much an intervention changes
expected spread versus the untreated baseline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from kairos.core.interfaces import GraphStore
from kairos.graph import schema
from kairos.graph.store_memory import MemoryGraphStore
from kairos.prediction.cascade import CascadeSimulator

__all__ = ["DigitalTwin"]


def _copy_into(src: MemoryGraphStore, dst: MemoryGraphStore) -> None:
    for node in src.nodes():
        attrs = {k: v for k, v in node.items() if k not in ("id", "kind")}
        dst.add_node(node["id"], node.get("kind", schema.UNKNOWN), **attrs)
    for edge in src.edges():
        attrs = {k: v for k, v in edge.items() if k not in ("src", "dst", "kind")}
        ts = attrs.pop("ts", None)
        dst.add_edge(edge["src"], edge["dst"], edge["kind"], ts=ts, **attrs)


class DigitalTwin:
    """Isolated copy of an event's causal neighbourhood for what-if runs."""

    def __init__(
        self,
        store: GraphStore,
        center: str,
        depth: int = 2,
        runs: int | None = None,
        seed: int | None = None,
        decay: float = 0.65,
    ) -> None:
        if store.get_node(center) is None:
            raise KeyError(f"unknown center node: {center!r}")
        self.center = center
        self.depth = int(depth)
        snapshot = store.subgraph(center, depth=self.depth)
        self.graph = MemoryGraphStore()
        for node in snapshot["nodes"]:
            attrs = {k: v for k, v in node.items() if k not in ("id", "kind")}
            self.graph.add_node(node["id"], node.get("kind", schema.UNKNOWN), **attrs)
        for edge in snapshot["edges"]:
            attrs = {k: v for k, v in edge.items() if k not in ("src", "dst", "kind")}
            ts = attrs.pop("ts", None)
            self.graph.add_edge(edge["src"], edge["dst"], edge["kind"], ts=ts, **attrs)
        self._runs = runs
        self._seed = seed
        self._decay = float(decay)

    # -- rollouts --------------------------------------------------------------- #
    def _simulator(self, graph: MemoryGraphStore) -> CascadeSimulator:
        return CascadeSimulator(
            graph,
            runs=self._runs,
            max_depth=self.depth + 2,
            seed=self._seed,
            decay=self._decay,
        )

    def rollout(
        self,
        sources: str | Sequence[str] | None = None,
        severity: float | Mapping[str, float] = 1.0,
    ) -> dict:
        """Cascade from ``sources`` (defaults to the twin's center node)."""
        return self._simulator(self.graph).simulate(sources or self.center, severity)

    def compare(
        self,
        remove: str | None = None,
        weaken: tuple[str, str] | None = None,
        factor: float = 0.5,
        sources: str | Sequence[str] | None = None,
        severity: float | Mapping[str, float] = 1.0,
    ) -> dict:
        """Baseline vs. one intervention; returns both runs plus deltas.

        Exactly one of ``remove`` (a node id) or ``weaken`` (a ``(src, dst)``
        causal edge, confidence scaled by ``factor``) may be given.
        """
        if (remove is None) == (weaken is None):
            raise ValueError("give exactly one of remove= or weaken=")
        if weaken is not None and not 0.0 <= factor <= 1.0:
            raise ValueError("factor must be in [0, 1]")
        sources = sources or self.center

        graph = MemoryGraphStore()
        _copy_into(self.graph, graph)
        if remove is not None:
            if remove == sources or (isinstance(sources, (list, tuple)) and remove in sources):
                raise ValueError("cannot remove the rollout source node")
            graph.remove_node(remove)
        else:
            src, dst = weaken
            for edge in graph.edges():
                if (
                    edge.get("src") == src
                    and edge.get("dst") == dst
                    and edge.get("kind") in schema.CAUSAL_EDGE_KINDS
                ):
                    base = float(edge.get("confidence", schema.confidence_for(edge["kind"])))
                    attrs = {k: v for k, v in edge.items()
                             if k not in ("src", "dst", "kind", "confidence")}
                    ts = attrs.pop("ts", None)
                    graph.add_edge(src, dst, edge["kind"], ts=ts,
                                   confidence=base * factor, **attrs)

        baseline = self.rollout(sources, severity)
        intervention = self._simulator(graph).simulate(sources, severity)

        base_prob = {d["id"]: d["probability"] for d in baseline["nodes"]}
        new_prob = {d["id"]: d["probability"] for d in intervention["nodes"]}
        node_deltas = {
            nid: round(base_prob.get(nid, 0.0) - new_prob.get(nid, 0.0), 4)
            for nid in set(base_prob) | set(new_prob)
        }
        node_deltas = {k: v for k, v in node_deltas.items() if v}
        return {
            "baseline": baseline,
            "intervention": intervention,
            "delta_mean_total_impact": round(
                baseline["mean_total_impact"] - intervention["mean_total_impact"], 4
            ),
            "delta_mean_affected_nodes": round(
                baseline["mean_affected_nodes"] - intervention["mean_affected_nodes"], 2
            ),
            "node_deltas": dict(sorted(node_deltas.items(), key=lambda kv: -kv[1])),
        }

    # -- introspection -------------------------------------------------------- #
    def summary(self) -> dict:
        stats = self.graph.stats()
        return {
            "center": self.center,
            "depth": self.depth,
            **stats,
            "causal_edges": sum(
                1 for e in self.graph.edges() if e.get("kind") in schema.CAUSAL_EDGE_KINDS
            ),
        }
