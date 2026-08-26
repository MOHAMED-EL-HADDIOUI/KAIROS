"""Neo4j-backed temporal property graph (docker mode).

Speaks the same :class:`~kairos.core.interfaces.GraphStore` API as
:class:`~kairos.graph.store_memory.MemoryGraphStore` via Cypher. Requires
``pip install "kairos[neo4j]"`` and a running Neo4j (``docker compose up``).

Label/relationship strategy: one generic ``:Node`` label with a ``kind``
property and one ``:REL`` relationship type with a ``kind`` property. This
keeps every query parameterised (no dynamic-label injection surface) and
mirrors the memory store's ``(src, dst, kind)`` upsert semantics via MERGE.
"""

from __future__ import annotations

import logging
from typing import Any

from kairos.config import Settings
from kairos.core.interfaces import GraphStore
from kairos.graph import schema

log = logging.getLogger("kairos.graph.store_neo4j")

_MAX_DEPTH = 6  # clamp for variable-length path interpolation
_MAX_PATHS = 256
_PRIMITIVES = (bool, int, float, str)


def _clean_props(attrs: dict) -> dict:
    """Neo4j properties must be primitives or lists of them; drop the rest."""
    out: dict[str, Any] = {}
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, _PRIMITIVES):
            out[key] = value
        elif isinstance(value, (list, tuple)) and all(
            isinstance(v, _PRIMITIVES) for v in value
        ):
            out[key] = list(value)
    return out


def _node_dict(node: Any) -> dict:
    d = dict(node)
    nid = d.pop("id", None)
    return {"id": nid, **d}


class Neo4jGraphStore(GraphStore):
    """Cypher implementation of the temporal property graph API."""

    def __init__(self, settings: Settings) -> None:
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:  # pragma: no cover - needs the [neo4j] extra
            raise RuntimeError(
                'neo4j driver not installed; pip install "kairos[neo4j]"'
            ) from exc
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        self._ensure_constraints()

    # -- plumbing ----------------------------------------------------------- #
    def _run(self, query: str, **params: Any) -> list[dict]:
        with self._driver.session() as session:  # pragma: no cover - needs server
            return session.run(query, **params).data()

    def _ensure_constraints(self) -> None:
        try:  # pragma: no cover - needs server
            self._run(
                "CREATE CONSTRAINT node_id_unique IF NOT EXISTS "
                "FOR (n:Node) REQUIRE n.id IS UNIQUE"
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("could not create uniqueness constraint: %s", exc)

    # -- writes ------------------------------------------------------------- #
    def add_node(self, id: str, kind: str, **attrs: Any) -> None:
        props = _clean_props(attrs)
        props["kind"] = kind
        self._run(
            "MERGE (n:Node {id: $id}) SET n += $props",
            id=id,
            props=props,
        )

    def add_edge(
        self, src: str, dst: str, kind: str, ts: Any = None, **attrs: Any
    ) -> None:
        props = _clean_props(attrs)
        props["kind"] = kind
        ts_v = schema.to_ts(ts)
        if ts_v is not None:
            props["ts"] = ts_v
        self._run(
            "MATCH (a:Node {id: $src}), (b:Node {id: $dst}) "
            "MERGE (a)-[r:REL {kind: $kind}]->(b) SET r += $props",
            src=src,
            dst=dst,
            kind=kind,
            props=props,
        )

    def remove_node(self, id: str) -> None:
        self._run("MATCH (n:Node {id: $id}) DETACH DELETE n", id=id)

    # -- reads ---------------------------------------------------------------- #
    def get_node(self, id: str) -> dict | None:
        rows = self._run("MATCH (n:Node {id: $id}) RETURN n", id=id)
        return _node_dict(rows[0]["n"]) if rows else None

    def nodes(self, kind: str | None = None) -> list[dict]:
        if kind is None:
            rows = self._run("MATCH (n:Node) RETURN n ORDER BY n.id")
        else:
            rows = self._run(
                "MATCH (n:Node {kind: $kind}) RETURN n ORDER BY n.id", kind=kind
            )
        return [_node_dict(r["n"]) for r in rows]

    def edges(self, kind: str | None = None) -> list[dict]:
        if kind is None:
            query = (
                "MATCH (a:Node)-[r:REL]->(b:Node) "
                "RETURN a.id AS src, b.id AS dst, r AS rel ORDER BY r.ts"
            )
            rows = self._run(query)
        else:
            query = (
                "MATCH (a:Node)-[r:REL {kind: $kind}]->(b:Node) "
                "RETURN a.id AS src, b.id AS dst, r AS rel ORDER BY r.ts"
            )
            rows = self._run(query, kind=kind)
        return [{"src": r["src"], "dst": r["dst"], **dict(r["rel"])} for r in rows]

    def edges_since(self, ts: Any) -> list[dict]:
        ts_v = schema.to_ts(ts)
        rows = self._run(
            "MATCH (a:Node)-[r:REL]->(b:Node) WHERE r.ts >= $ts "
            "RETURN a.id AS src, b.id AS dst, r AS rel ORDER BY r.ts",
            ts=ts_v,
        )
        return [{"src": r["src"], "dst": r["dst"], **dict(r["rel"])} for r in rows]

    def neighbors(
        self,
        id: str,
        kind: str | None = None,
        direction: str = "both",
        edge_kind: str | None = None,
    ) -> list[dict]:
        """Adjacent nodes, sorted by id; each item carries ``edge`` metadata."""
        if direction not in ("both", "in", "out"):
            raise ValueError(f"direction must be both|in|out, got {direction!r}")
        arrow = {"out": "-[r:REL]->", "in": "<-[r:REL]-", "both": "-[r:REL]-"}[direction]
        where: list[str] = []
        params: dict[str, Any] = {"id": id}
        if kind is not None:
            where.append("m.kind = $nkind")
            params["nkind"] = kind
        if edge_kind is not None:
            where.append("r.kind = $ekind")
            params["ekind"] = edge_kind
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        rows = self._run(
            f"MATCH (n:Node {{id: $id}}){arrow}(m:Node){clause} "
            "RETURN m AS node, properties(r) AS rel ORDER BY m.id",
            **params,
        )
        out: list[dict] = []
        seen: set[str] = set()
        for row in rows:  # first-seen edge wins per neighbour
            node = _node_dict(row["node"])
            if node["id"] in seen:
                continue
            seen.add(node["id"])  # type: ignore[arg-type]
            out.append({**node, "edge": dict(row["rel"])})
        return out

    def subgraph(self, center: str, depth: int = 2) -> dict:
        d = min(max(0, int(depth)), _MAX_DEPTH)
        node_rows = self._run(
            f"MATCH p = (c:Node {{id: $id}})-[*0..{d}]-(x:Node) "
            "UNWIND nodes(p) AS n WITH DISTINCT n RETURN n ORDER BY n.id",
            id=center,
        )
        nodes = [_node_dict(r["n"]) for r in node_rows]
        ids = [n["id"] for n in nodes]
        if not ids:
            return {"nodes": [], "edges": []}
        edge_rows = self._run(
            "MATCH (a:Node)-[r:REL]->(b:Node) "
            "WHERE a.id IN $ids AND b.id IN $ids "
            "RETURN a.id AS src, b.id AS dst, r AS rel ORDER BY r.ts",
            ids=ids,
        )
        edges = [
            {"src": r["src"], "dst": r["dst"], **dict(r["rel"])} for r in edge_rows
        ]
        return {"nodes": nodes, "edges": edges}

    # -- causal queries -------------------------------------------------------- #
    def causal_paths(
        self, src: str, dst: str | None = None, max_depth: int = 3
    ) -> list[list[str]]:
        d = min(max(1, int(max_depth)), _MAX_DEPTH)
        target = " {id: $dst}" if dst is not None else ""
        params: dict[str, Any] = {"src": src, "causal": sorted(schema.CAUSAL_EDGE_KINDS)}
        if dst is not None:
            params["dst"] = dst
        rows = self._run(
            f"MATCH p = (a:Node {{id: $src}})-[*1..{d}]->(b:Node{target}) "
            "WHERE ALL(r IN relationships(p) WHERE r.kind IN $causal) "
            f"RETURN [n IN nodes(p) | n.id] AS path LIMIT {_MAX_PATHS}",
            **params,
        )
        paths = [list(r["path"]) for r in rows]
        return sorted(paths, key=lambda p: (len(p), p))

    # -- lifecycle -------------------------------------------------------------- #
    def close(self) -> None:
        self._driver.close()


__all__ = ["Neo4jGraphStore"]
