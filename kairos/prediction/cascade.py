"""Monte Carlo cascade propagation over the causal knowledge graph.

Each run samples which causal edges fire (Bernoulli per edge confidence),
pushes impact outward from the seed nodes up to ``max_depth`` hops, and
attenuates it by ``decay`` per hop. Aggregating across runs yields, per node:
impact probability, expected and worst-case impact, and the depth at which
the effect first appears — the ranked 2nd/3rd-order effects the alert layer
consumes.

If the optional Rust kernel (``rust_sim/``) is compiled and importable as
``kairos_rust_sim.run_cascade`` it is used transparently; the pure-Python
path here is the reference implementation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from kairos.config import get_settings
from kairos.core.interfaces import GraphStore
from kairos.graph import schema

__all__ = ["CascadeSimulator"]


def _rust_kernel():
    """Optional compiled fast path; None when the extension is absent."""
    try:
        import kairos_rust_sim
    except ImportError:
        return None
    kernel = getattr(kairos_rust_sim, "run_cascade", None)
    return kernel if callable(kernel) else None


class CascadeSimulator:
    """Monte Carlo cascade propagation over a GraphStore's causal edges."""

    def __init__(
        self,
        store: GraphStore,
        runs: int | None = None,
        max_depth: int | None = None,
        seed: int | None = None,
        decay: float = 0.65,
        threshold: float = 0.05,
    ) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        if threshold < 0:
            raise ValueError("threshold must be >= 0")
        settings = get_settings()
        self.store = store
        self.runs = int(runs if runs is not None else settings.monte_carlo_runs)
        self.max_depth = int(max_depth if max_depth is not None else settings.cascade_max_depth)
        self.seed = int(settings.seed if seed is None else seed)
        self.decay = float(decay)
        self.threshold = float(threshold)

    # -- graph → compact form ------------------------------------------------ #
    def _adjacency(self) -> tuple[list[str], dict[str, int], dict[int, list[tuple[int, float]]]]:
        ids: list[str] = []
        index: dict[str, int] = {}
        adj: dict[int, list[tuple[int, float]]] = {}
        for edge in self.store.edges():
            if edge.get("kind") not in schema.CAUSAL_EDGE_KINDS:
                continue
            try:
                conf = float(edge.get("confidence", schema.confidence_for(edge["kind"])))
            except (TypeError, ValueError):
                conf = schema.confidence_for(edge["kind"])
            conf = min(max(conf, 0.0), 1.0)
            for nid in (edge["src"], edge["dst"]):
                if nid not in index:
                    index[nid] = len(ids)
                    ids.append(nid)
            adj.setdefault(index[edge["src"]], []).append((index[edge["dst"]], conf))
        return ids, index, adj

    # -- simulation ------------------------------------------------------------- #
    def simulate(self, sources: str | Sequence[str], severity: float | Mapping[str, float] = 1.0) -> dict:
        """Run the Monte Carlo cascade from ``sources``.

        ``severity`` is either a scalar applied to every source or a mapping
        of source node id → initial impact. Returns aggregate impact stats
        per node, ranked by impact probability.
        """
        if isinstance(sources, str):
            sources = [sources]
        sources = list(sources)
        if not sources:
            raise ValueError("at least one source node is required")

        ids, index, adj = self._adjacency()
        for s in sources:
            if s not in index:  # seed-only node with no causal edges yet
                index[s] = len(ids)
                ids.append(s)
        if isinstance(severity, Mapping):
            seed_impact = {index[s]: float(severity.get(s, 1.0)) for s in sources}
        else:
            seed_impact = {index[s]: float(severity) for s in sources}

        n = len(ids)
        hits = np.zeros(n)
        impact_sum = np.zeros(n)
        max_impact = np.zeros(n)
        depth_sum = np.zeros(n)
        depth_min = np.full(n, np.inf)
        total_impact_sum = 0.0
        affected_sum = 0

        kernel = _rust_kernel()
        if kernel is not None:
            # compact edge lists for the FFI
            srcs, dsts, confs = [], [], []
            for i in sorted(adj):
                for dst, conf in adj[i]:
                    srcs.append(i)
                    dsts.append(dst)
                    confs.append(conf)
            res = kernel(
                srcs, dsts, confs,
                seed_impact,
                self.runs, self.max_depth, self.decay, self.threshold, self.seed,
            )
            (hits, impact_sum, max_impact, depth_sum, depth_min,
             total_impact_sum, affected_sum) = res
            depth_min = np.asarray(depth_min, dtype=np.float64)
        else:
            rng = np.random.default_rng(self.seed)
            for _ in range(self.runs):
                impact = dict(seed_impact)
                first_depth = {i: 0 for i in seed_impact}
                frontier = list(seed_impact)
                for depth in range(1, self.max_depth + 1):
                    nxt: list[int] = []
                    seen: set[int] = set()
                    for node in frontier:
                        imp = impact[node]
                        if imp < self.threshold:
                            continue
                        for dst, conf in adj.get(node, ()):
                            if rng.random() >= conf:
                                continue
                            transmitted = imp * self.decay
                            if transmitted < self.threshold:
                                continue
                            if transmitted > impact.get(dst, 0.0):
                                impact[dst] = transmitted
                                if dst not in first_depth:
                                    first_depth[dst] = depth
                                if dst not in seen:
                                    seen.add(dst)
                                    nxt.append(dst)
                    frontier = nxt
                    if not frontier:
                        break
                for i, imp in impact.items():
                    hits[i] += 1
                    impact_sum[i] += imp
                    if imp > max_impact[i]:
                        max_impact[i] = imp
                    d = first_depth[i]
                    depth_sum[i] += d
                    if d < depth_min[i]:
                        depth_min[i] = d
                total_impact_sum += sum(impact.values())
                affected_sum += len(impact) - len(seed_impact)

        nodes_out: list[dict] = []
        for i, nid in enumerate(ids):
            if hits[i] == 0:
                continue
            node = self.store.get_node(nid) or {}
            nodes_out.append({
                "id": nid,
                "name": node.get("name") or node.get("title") or nid,
                "probability": round(float(hits[i] / self.runs), 4),
                "mean_impact": round(float(impact_sum[i] / hits[i]), 4),
                "max_impact": round(float(max_impact[i]), 4),
                "mean_depth": round(float(depth_sum[i] / hits[i]), 2),
                "min_depth": int(depth_min[i]),
            })
        nodes_out.sort(key=lambda d: (-d["probability"], -d["mean_impact"], d["id"]))
        by_depth: dict[int, list[str]] = {}
        for d in nodes_out:
            by_depth.setdefault(d["min_depth"], []).append(d["id"])
        return {
            "sources": sources,
            "runs": self.runs,
            "seed": self.seed,
            "decay": self.decay,
            "threshold": self.threshold,
            "max_depth": self.max_depth,
            "backend": "rust" if kernel is not None else "python",
            "nodes": nodes_out,
            "by_depth": {k: by_depth[k] for k in sorted(by_depth)},
            "mean_total_impact": round(float(total_impact_sum / self.runs), 4),
            "mean_affected_nodes": round(float(affected_sum / self.runs), 2),
        }
