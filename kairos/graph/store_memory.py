"""In-memory temporal property graph (NetworkX-backed).

The default :class:`~kairos.core.interfaces.GraphStore` used in memory mode:
zero services, thread-safe, with an insertion-ordered edge log that doubles
as the temporal index. A ``MultiDiGraph`` keeps one edge per
``(src, dst, kind)`` triple — re-adding the same triple updates it in place,
matching the Neo4j store's ``MERGE`` semantics.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from kairos.core.interfaces import GraphStore, Locked
from kairos.graph import schema

_MAX_PATHS = 256


class MemoryGraphStore(GraphStore, Locked):
    """Temporal property graph over a NetworkX ``MultiDiGraph``."""

    def __init__(self) -> None:
        Locked.__init__(self)
        self._g = nx.MultiDiGraph()
        # insertion-ordered temporal index; values are the *live* edge dicts
        self._edge_log: list[dict] = []
        self._edge_index: dict[tuple[str, str, str], dict] = {}

    # -- writes ------------------------------------------------------------- #
    def add_node(self, id: str, kind: str, **attrs: Any) -> None:
        """Upsert a node. First write sets the kind; later writes merge attrs."""
        with self.lock:
            data = self._g.nodes.get(id)
            if data is None:
                self._g.add_node(id, kind=kind, **attrs)
            else:
                data.update(attrs)

    def add_edge(
        self, src: str, dst: str, kind: str, ts: Any = None, **attrs: Any
    ) -> None:
        """Upsert the edge ``(src, dst, kind)``; endpoints are auto-created."""
        with self.lock:
            for endpoint in (src, dst):
                if not self._g.has_node(endpoint):
                    self._g.add_node(endpoint, kind=schema.UNKNOWN)
            ts_v = schema.to_ts(ts)
            record = {"src": src, "dst": dst, "kind": kind, "ts": ts_v, **attrs}
            self._g.add_edge(src, dst, key=kind, **record)
            key = (src, dst, kind)
            existing = self._edge_index.get(key)
            if existing is None:
                # store shares the same dict object in both structures
                self._edge_index[key] = record
                self._edge_log.append(record)
            else:
                existing.update(record)

    def remove_node(self, id: str) -> None:
        with self.lock:
            if self._g.has_node(id):
                self._g.remove_node(id)
            self._edge_log = [
                e for e in self._edge_log if e["src"] != id and e["dst"] != id
            ]
            self._edge_index = {
                k: v for k, v in self._edge_index.items() if k[0] != id and k[1] != id
            }

    # -- reads ---------------------------------------------------------------- #
    def get_node(self, id: str) -> dict | None:
        with self.lock:
            data = self._g.nodes.get(id)
            return None if data is None else {"id": id, **dict(data)}

    def nodes(self, kind: str | None = None) -> list[dict]:
        with self.lock:
            out = []
            for nid, data in self._g.nodes.items():
                if kind is not None and data.get("kind") != kind:
                    continue
                out.append({"id": nid, **dict(data)})
            return out

    def edges(self, kind: str | None = None) -> list[dict]:
        with self.lock:
            log = self._edge_log if kind is None else [
                e for e in self._edge_log if e["kind"] == kind
            ]
            return [dict(e) for e in log]

    def edges_since(self, ts: Any) -> list[dict]:
        """Edges recorded at or after ``ts`` (temporal index query)."""
        out = []
        with self.lock:
            for e in self._edge_log:
                t = e.get("ts")
                if t is None:
                    continue
                try:
                    if t >= ts:
                        out.append(dict(e))
                except TypeError:  # incomparable timestamp types
                    continue
        return out

    def neighbors(
        self,
        id: str,
        kind: str | None = None,
        direction: str = "both",
        edge_kind: str | None = None,
    ) -> list[dict]:
        """Adjacent nodes, sorted by id; each item carries ``edge`` metadata.

        ``kind`` filters the *node* kind, ``edge_kind`` the connecting edge.
        """
        if direction not in ("both", "in", "out"):
            raise ValueError(f"direction must be both|in|out, got {direction!r}")
        with self.lock:
            if not self._g.has_node(id):
                return []
            found: dict[str, dict] = {}
            if direction in ("out", "both"):
                for _, dst, data in self._g.out_edges(id, data=True):
                    self._consider(found, dst, data, kind, edge_kind)
            if direction in ("in", "both"):
                for src, _, data in self._g.in_edges(id, data=True):
                    self._consider(found, src, data, kind, edge_kind)
            return [found[nid] for nid in sorted(found)]

    def _consider(
        self,
        found: dict[str, dict],
        nid: str,
        edge_data: dict,
        kind: str | None,
        edge_kind: str | None,
    ) -> None:
        if nid in found:  # first-seen edge wins per neighbour
            return
        if edge_kind is not None and edge_data.get("kind") != edge_kind:
            return
        node = self._g.nodes[nid]
        if kind is not None and node.get("kind") != kind:
            return
        found[nid] = {"id": nid, **dict(node), "edge": dict(edge_data)}

    def subgraph(self, center: str, depth: int = 2) -> dict:
        with self.lock:
            if not self._g.has_node(center):
                return {"nodes": [], "edges": []}
            seen = {center}
            frontier = [center]
            for _ in range(max(0, int(depth))):
                nxt = []
                for n in frontier:
                    for m in (*self._g.successors(n), *self._g.predecessors(n)):
                        if m not in seen:
                            seen.add(m)
                            nxt.append(m)
                frontier = nxt
            nodes = [{"id": n, **dict(self._g.nodes[n])} for n in sorted(seen)]
            edges = [
                dict(e) for e in self._edge_log if e["src"] in seen and e["dst"] in seen
            ]
            return {"nodes": nodes, "edges": edges}

    # -- causal queries -------------------------------------------------------- #
    def causal_paths(
        self, src: str, dst: str | None = None, max_depth: int = 3
    ) -> list[list[str]]:
        """Directed paths over CAUSES/AFFECTS edges, shortest first."""
        with self.lock:
            if not self._g.has_node(src):
                return []
            paths: list[list[str]] = []
            stack: list[list[str]] = [[src]]
            while stack and len(paths) < _MAX_PATHS:
                path = stack.pop()
                if len(path) - 1 >= max_depth:
                    continue
                node = path[-1]
                for _, nxt, data in self._g.out_edges(node, data=True):
                    if data.get("kind") not in schema.CAUSAL_EDGE_KINDS:
                        continue
                    if nxt in path:  # cycle guard
                        continue
                    new = [*path, nxt]
                    paths.append(new)
                    stack.append(new)
            if dst is not None:
                paths = [p for p in paths if p[-1] == dst]
            return sorted(paths, key=lambda p: (len(p), p))

    # -- convenience ------------------------------------------------------------- #
    def copy(self) -> MemoryGraphStore:
        """Deep-enough clone for counterfactual experiments."""
        with self.lock:
            clone = MemoryGraphStore()
            clone._g = self._g.copy()
            for record in self._edge_log:
                new = dict(record)
                clone._edge_log.append(new)
                clone._edge_index[(new["src"], new["dst"], new["kind"])] = new
            return clone

    def stats(self) -> dict:
        with self.lock:
            nodes_by_kind: dict[str, int] = {}
            for _, data in self._g.nodes.items():
                k = data.get("kind", schema.UNKNOWN)
                nodes_by_kind[k] = nodes_by_kind.get(k, 0) + 1
            edges_by_kind: dict[str, int] = {}
            for e in self._edge_log:
                edges_by_kind[e["kind"]] = edges_by_kind.get(e["kind"], 0) + 1
            return {
                "nodes": self._g.number_of_nodes(),
                "edges": len(self._edge_log),
                "nodes_by_kind": nodes_by_kind,
                "edges_by_kind": edges_by_kind,
            }


__all__ = ["MemoryGraphStore"]
