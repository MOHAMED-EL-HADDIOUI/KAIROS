"""TGN-lite temporal node embeddings over the knowledge graph.

Each node keeps a *memory vector* updated every time it participates in an
observation: ``memory <- decay * memory + (1 - decay) * message``. Messages
blend the node's deterministic identity vector with the *role vector* of the
edge kind involved, so nodes that keep interacting (and through the same
relation kinds) drift together in embedding space. That makes cosine
similarity a cheap, dependency-free link-prediction score — no training,
fully deterministic, cheap enough to run on every event.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from kairos.graph import schema


def _seed_vector(seed: str, dim: int) -> np.ndarray:
    """Deterministic unit vector derived from a string seed (sha256 -> [-1, 1])."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    raw = np.frombuffer(digest, dtype=np.uint8)
    raw = np.tile(raw, int(np.ceil(dim / len(raw))))[:dim]
    vec = raw.astype(np.float32) / 127.5 - 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class TemporalMemory:
    """Per-node memory vectors with exponential-recency updates."""

    def __init__(self, dim: int = 128, decay: float = 0.85) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        self.dim = dim
        self.decay = decay
        self._memory: dict[str, np.ndarray] = {}
        self._last_ts: dict[str, Any] = {}

    # -- updates ------------------------------------------------------------ #
    def observe(self, node_id: str, message: np.ndarray | None = None, ts: Any = None) -> None:
        """Fold one observation into a node's memory (identity vector by default)."""
        msg = (
            _seed_vector(node_id, self.dim)
            if message is None
            else np.asarray(message, dtype=np.float32)
        )
        cur = self._memory.get(node_id)
        self._memory[node_id] = (
            msg if cur is None else self.decay * cur + (1.0 - self.decay) * msg
        )
        self._last_ts[node_id] = schema.to_ts(ts)

    def observe_edge(self, src: str, dst: str, kind: str, ts: Any = None) -> None:
        """Blend both endpoints toward their identity mixed with the edge's role."""
        role = _seed_vector(f"edge:{kind}", self.dim)
        self.observe(src, self._message(src, role), ts)
        self.observe(dst, self._message(dst, role), ts)

    def _message(self, node_id: str, role: np.ndarray) -> np.ndarray:
        msg = _seed_vector(node_id, self.dim) + role
        norm = float(np.linalg.norm(msg))
        return msg / norm if norm > 0 else msg

    # -- reads -------------------------------------------------------------- #
    def embedding(self, node_id: str) -> list[float]:
        """Normalised memory (or identity seed for never-observed nodes)."""
        vec = self._memory.get(node_id)
        if vec is None:
            return _seed_vector(node_id, self.dim).tolist()
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else vec.tolist()

    def link_score(self, a: str, b: str) -> float:
        """Cosine similarity between two node memories."""
        return _cosine(
            np.asarray(self.embedding(a), dtype=np.float32),
            np.asarray(self.embedding(b), dtype=np.float32),
        )

    def top_candidates(self, src: str, candidates: list[str], k: int = 10) -> list[dict]:
        """Rank ``candidates`` by link score against ``src`` (stable tie-break)."""
        scored = [
            {"id": c, "score": round(self.link_score(src, c), 6)} for c in candidates
        ]
        scored.sort(key=lambda item: (-item["score"], item["id"]))
        return scored[: max(0, k)]

    def seen(self, node_id: str) -> bool:
        return node_id in self._memory

    def last_ts(self, node_id: str) -> Any:
        return self._last_ts.get(node_id)


class TemporalIndex:
    """Graph-level wrapper: replay history into memories, then suggest links."""

    def __init__(self, memory: TemporalMemory) -> None:
        self.memory = memory

    @classmethod
    def from_graph(cls, store: Any, dim: int = 128, decay: float = 0.85) -> TemporalIndex:
        """Replay a store's edges in temporal order into a fresh memory bank."""
        idx = cls(TemporalMemory(dim=dim, decay=decay))
        for node in store.nodes():
            idx.memory.observe(node["id"])
        for edge in store.edges():  # insertion / ts order == temporal order
            idx.memory.observe_edge(edge["src"], edge["dst"], edge["kind"], edge.get("ts"))
        return idx

    def observe_event(
        self,
        event_id: str,
        mentions: list[str],
        region: str | None = None,
        ts: Any = None,
    ) -> None:
        """Fold a freshly ingested event into the index (no full rebuild)."""
        self.memory.observe(event_id, ts=ts)
        for ent in mentions:
            self.memory.observe_edge(event_id, ent, schema.MENTIONS, ts)
        if region:
            self.memory.observe_edge(event_id, region, schema.LOCATED_IN, ts)

    def suggest_links(self, store: Any, src: str, k: int = 10) -> list[dict]:
        """Top-k not-yet-connected nodes, ranked by temporal similarity."""
        connected = {src, *(n["id"] for n in store.neighbors(src))}
        candidates = [n["id"] for n in store.nodes() if n["id"] not in connected]
        return self.memory.top_candidates(src, candidates, k=k)


__all__ = ["TemporalMemory", "TemporalIndex"]
