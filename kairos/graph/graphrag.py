"""GraphRAG: subgraph retrieval for agent prompts + counterfactual queries.

``retrieve``/``context_block`` package neighbourhoods as compact text that
specialist agents can reason over; ``counterfactual`` answers "what loses
causal reach if this node disappears?" on a cheap in-memory snapshot, so it
works identically against the memory store and Neo4j.
"""

from __future__ import annotations

from kairos.core.interfaces import GraphStore
from kairos.graph import schema
from kairos.graph.store_memory import MemoryGraphStore


def materialize(store: GraphStore, center: str, depth: int = 2) -> MemoryGraphStore:
    """Portable snapshot of ``center``'s neighbourhood as a MemoryGraphStore.

    Lets graph algorithms (counterfactuals, experiments) run on any backend
    without mutating the source of truth.
    """
    snap = store.subgraph(center, depth=depth)
    out = MemoryGraphStore()
    for node in snap["nodes"]:
        d = dict(node)
        nid = d.pop("id")
        kind = d.pop("kind", schema.UNKNOWN)
        out.add_node(nid, kind, **d)
    for edge in snap["edges"]:
        d = dict(edge)
        src, dst, kind = d.pop("src"), d.pop("dst"), d.pop("kind")
        out.add_edge(src, dst, kind, ts=d.pop("ts", None), **d)
    return out


class GraphRAG:
    """Retrieval + counterfactual reasoning over a GraphStore."""

    def __init__(self, store: GraphStore, depth: int = 2, max_nodes: int = 64) -> None:
        self.store = store
        self.depth = depth
        self.max_nodes = max_nodes

    # -- resolution --------------------------------------------------------- #
    def resolve(self, query: str) -> str | None:
        """Map a human query to a node id: exact id, canonical id, then name."""
        q = query.strip()
        if not q:
            return None
        if self.store.get_node(q):
            return q
        for candidate in (schema.entity_id(q), schema.region_id(q)):
            if self.store.get_node(candidate):
                return candidate
        needle = schema.normalize_name(q).lower()
        for node in self.store.nodes():
            name = str(node.get("name") or node.get("title") or "")
            if name and schema.normalize_name(name).lower() == needle:
                return node["id"]
        return None

    # -- retrieval ------------------------------------------------------------ #
    def retrieve(self, queries: list[str], depth: int | None = None) -> dict:
        """Union of neighbourhoods around each query (nodes deduped, capped)."""
        d = self.depth if depth is None else depth
        nodes: dict[str, dict] = {}
        edges: dict[tuple[str, str, str], dict] = {}
        for q in queries:
            center = self.resolve(q) or q.strip()
            snap = self.store.subgraph(center, depth=d)
            for node in snap["nodes"]:
                nodes.setdefault(node["id"], node)
            for edge in snap["edges"]:
                edges.setdefault((edge["src"], edge["dst"], edge["kind"]), edge)
            if len(nodes) >= self.max_nodes:
                break
        if len(nodes) > self.max_nodes:
            keep = set(list(nodes)[: self.max_nodes])
            nodes = {k: v for k, v in nodes.items() if k in keep}
            edges = {
                k: v for k, v in edges.items() if k[0] in keep and k[1] in keep
            }
        return {
            "nodes": [nodes[k] for k in sorted(nodes)],
            "edges": list(edges.values()),
        }

    def context_block(self, queries: list[str], depth: int | None = None) -> str:
        """Render the retrieved subgraph as compact text for an LLM prompt."""
        sub = self.retrieve(queries, depth)
        if not sub["nodes"]:
            return "Subgraph: (no matching nodes)"
        lines = ["Subgraph:"]
        for node in sub["nodes"]:
            label = node.get("name") or node.get("title") or ""
            suffix = f": {label}" if label and label != node["id"] else ""
            lines.append(f"- [{node.get('kind', '?')}] {node['id']}{suffix}")
        lines.append("Edges:")
        for edge in sub["edges"]:
            conf = edge.get("confidence")
            suffix = f" (conf {conf:.2f})" if isinstance(conf, (int, float)) else ""
            lines.append(f"- {edge['src']} --{edge['kind']}--> {edge['dst']}{suffix}")
        return "\n".join(lines)

    # -- counterfactuals ------------------------------------------------------- #
    def counterfactual(
        self, node: str, removed: bool = True, depth: int | None = None
    ) -> dict:
        """Causal-reach impact of removing ``node``.

        Reachability is measured from the node itself plus its direct causal
        predecessors (the origins that could feed cascades through it),
        before vs. after removal on a snapshot of the neighbourhood.
        """
        d = self.depth if depth is None else depth
        nid = self.resolve(node) or node.strip()
        snapshot = materialize(self.store, nid, depth=d)

        causal_edges = [
            e for e in snapshot.edges() if e["kind"] in schema.CAUSAL_EDGE_KINDS
        ]
        origins = {nid, *(e["src"] for e in causal_edges if e["dst"] == nid)}

        def reach(graph: MemoryGraphStore) -> set[str]:
            reached: set[str] = set()
            for origin in origins:
                for path in graph.causal_paths(origin):
                    reached.update(path[1:])
            reached.discard(nid)
            return reached

        before = reach(snapshot)

        orphaned: list[str] = []
        if removed:
            # direct causal successors whose only causal input was ``nid``
            successors = {e["dst"] for e in causal_edges if e["src"] == nid}
            for succ in successors:
                other_inputs = {
                    e["src"] for e in causal_edges if e["dst"] == succ
                } - {nid}
                if not other_inputs:
                    orphaned.append(succ)
            snapshot.remove_node(nid)

        after = reach(snapshot)
        lost = sorted(before - after)
        impact = len(lost) / len(before) if before else 0.0
        return {
            "node": nid,
            "removed": removed,
            "reachable_before": sorted(before),
            "reachable_after": sorted(after),
            "lost_reach": lost,
            "orphaned": sorted(orphaned),
            "impact": round(impact, 4),
        }

    # alias used by the agent tool-kit
    what_if = counterfactual


__all__ = ["GraphRAG", "materialize"]
