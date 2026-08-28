"""Graph tools: query the causal knowledge graph from inside an agent."""

from __future__ import annotations

from kairos.agents.runtime import ToolSpec
from kairos.core.interfaces import GraphStore
from kairos.graph import schema

__all__ = ["causal_paths_tool", "graph_query_tool"]


def _find_node(store: GraphStore, entity: str) -> dict | None:
    """Resolve a free-text entity to a graph node.

    Tries, in order: exact node id, the canonical ``ent:`` id derived from the
    name, exact (case-insensitive) name match, then substring match.
    """
    entity = entity.strip()
    if not entity:
        return None
    node = store.get_node(entity)
    if node is not None:
        return node
    node = store.get_node(schema.entity_id(entity))
    if node is not None:
        return node
    low = entity.lower()
    candidates = store.nodes()
    for n in candidates:
        name = str(n.get("name") or n.get("title") or "").lower()
        if name and name == low:
            return n
    for n in candidates:
        name = str(n.get("name") or n.get("title") or "").lower()
        if name and (low in name or name in low):
            return n
    return None


def _neighbor_rows(store: GraphStore, node_id: str, limit: int = 12) -> list[dict]:
    rows = []
    for nb in store.neighbors(node_id)[:limit]:
        edge = nb.get("edge", {})
        rows.append({
            "id": nb.get("id"),
            "name": nb.get("name") or nb.get("title") or nb.get("id"),
            "kind": nb.get("kind"),
            "edge_kind": edge.get("kind"),
            "direction": "out" if edge.get("src") == node_id else "in",
            "confidence": round(float(edge.get("confidence", 0.5)), 3),
        })
    return rows


def graph_query_tool(store: GraphStore) -> ToolSpec:
    """Look an entity up and return its causal neighbourhood."""

    def fn(args: dict, ctx) -> dict:
        node = _find_node(store, str(args.get("entity", "")))
        if node is None:
            return {"found": False, "entity": args.get("entity"),
                    "hint": "entity not in the knowledge graph yet"}
        try:
            depth = min(max(int(args.get("depth", 1)), 1), 3)
        except (TypeError, ValueError):
            depth = 1
        nid = node["id"]
        paths = store.causal_paths(nid, max_depth=depth)[:8]
        return {
            "found": True,
            "node": {"id": nid, "kind": node.get("kind"),
                     "name": node.get("name") or node.get("title") or nid},
            "neighbors": _neighbor_rows(store, nid),
            "causal_paths": paths,
        }

    return ToolSpec(
        "graph_query",
        "Look up an entity or node id in the causal knowledge graph; returns the "
        "node, its neighbours with edge kinds/confidence, and outgoing causal paths.",
        fn,
        {"entity": "entity name or node id", "depth": "path depth 1-3 (default 1)"},
        capability="graph.read",
    )


def causal_paths_tool(store: GraphStore) -> ToolSpec:
    """Directed causal paths between two nodes."""

    def fn(args: dict, ctx) -> dict:
        src = _find_node(store, str(args.get("src", args.get("from", ""))))
        if src is None:
            return {"found": False, "src": args.get("src")}
        dst_arg = str(args.get("dst", args.get("to", "")) or "").strip()
        dst = _find_node(store, dst_arg) if dst_arg else None
        try:
            max_depth = min(max(int(args.get("max_depth", 3)), 1), 4)
        except (TypeError, ValueError):
            max_depth = 3
        paths = store.causal_paths(src["id"], dst["id"] if dst else None, max_depth)[:12]
        return {"found": True, "src": src["id"],
                "dst": dst["id"] if dst else None, "paths": paths}

    return ToolSpec(
        "causal_paths",
        "List directed causal paths (CAUSES/AFFECTS edges) from src, optionally to dst.",
        fn,
        {"src": "source entity or node id", "dst": "optional target entity or node id",
         "max_depth": "1-4 (default 3)"},
        capability="graph.read",
    )
