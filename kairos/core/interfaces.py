"""Abstract interfaces for every external dependency.

KAIROS is built around a *dual-mode backend* pattern: each infrastructure
dependency (message broker, graph store, vector store, KV cache, LLM, encoder)
is an abstract base class here, with a dependency-free in-memory
implementation used for tests/offline mode and a Docker-backed implementation
selected at runtime by :mod:`kairos.core.registry`.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from kairos.core.events import Event


# --------------------------------------------------------------------------- #
# Messaging
# --------------------------------------------------------------------------- #
class Subscription(ABC):
    """A positioned cursor over one topic."""

    @abstractmethod
    def poll(self, timeout: float | None = None) -> Event | None:
        """Return the next event, or None after ``timeout`` seconds."""

    @abstractmethod
    def close(self) -> None: ...


class Broker(ABC):
    """Pub/sub event bus (Kafka in docker mode, in-process otherwise)."""

    @abstractmethod
    def publish(self, topic: str, event: Event) -> None: ...

    @abstractmethod
    def subscribe(self, topic: str) -> Subscription:
        """Subscribe from the *current* head of the topic."""

    @abstractmethod
    def history(self, topic: str) -> list[Event]:
        """All events published so far (memory mode: full log)."""

    @abstractmethod
    def topics(self) -> list[str]: ...

    def close(self) -> None:  # noqa: B027 - optional hook for real clients
        pass


# --------------------------------------------------------------------------- #
# Vector store
# --------------------------------------------------------------------------- #
class VectorStore(ABC):
    @abstractmethod
    def upsert(self, id: str, vector: list[float], metadata: dict | None = None) -> None: ...

    @abstractmethod
    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[tuple[str, float, dict]]:
        """Return (id, score, metadata) sorted by descending similarity."""

    @abstractmethod
    def count(self) -> int: ...


# --------------------------------------------------------------------------- #
# Knowledge graph
# --------------------------------------------------------------------------- #
class GraphStore(ABC):
    """Temporal property graph with causal-edge semantics."""

    # -- writes ---------------------------------------------------------
    @abstractmethod
    def add_node(self, id: str, kind: str, **attrs: Any) -> None: ...

    @abstractmethod
    def add_edge(
        self, src: str, dst: str, kind: str, ts: Any = None, **attrs: Any
    ) -> None: ...

    # -- reads ----------------------------------------------------------
    @abstractmethod
    def get_node(self, id: str) -> dict | None: ...

    @abstractmethod
    def nodes(self, kind: str | None = None) -> list[dict]: ...

    @abstractmethod
    def edges(self, kind: str | None = None) -> list[dict]: ...

    @abstractmethod
    def neighbors(
        self, id: str, kind: str | None = None, direction: str = "both"
    ) -> list[dict]:
        """Adjacent nodes; each item carries ``edge`` metadata."""

    @abstractmethod
    def subgraph(self, center: str, depth: int = 2) -> dict:
        """``{'nodes': [...], 'edges': [...]}`` around ``center``."""

    # -- causal queries --------------------------------------------------
    @abstractmethod
    def causal_paths(self, src: str, dst: str | None = None, max_depth: int = 3) -> list[list[str]]:
        """Directed paths following CAUSES/AFFECTS edges."""

    @abstractmethod
    def remove_node(self, id: str) -> None:
        """Used by counterfactual reasoning on graph copies."""


# --------------------------------------------------------------------------- #
# Shared KV memory (agents' scratchpad)
# --------------------------------------------------------------------------- #
class MemoryStore(ABC):
    @abstractmethod
    def set(self, key: str, value: Any) -> None: ...

    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any: ...

    @abstractmethod
    def append(self, key: str, value: Any) -> None:
        """List semantics — append to the list stored at ``key``."""

    @abstractmethod
    def keys(self, prefix: str = "") -> list[str]: ...


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #
class LLMClient(ABC):
    """Minimal completion interface shared by all providers."""

    name: str = "abstract"

    @abstractmethod
    def complete(self, system: str, prompt: str, *, json_mode: bool = False) -> str: ...

    def complete_json(self, system: str, prompt: str) -> dict:
        """Complete and robustly parse a JSON object from the reply."""
        import json
        import re

        raw = self.complete(system, prompt, json_mode=True)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return {"raw": raw}


# --------------------------------------------------------------------------- #
# Multi-modal encoders
# --------------------------------------------------------------------------- #
class Encoder(ABC):
    """Maps a raw modality payload to a fixed-size vector."""

    modality: str = "abstract"

    @abstractmethod
    def encode(self, payload: dict) -> list[float]: ...

    @property
    @abstractmethod
    def dim(self) -> int: ...


# --------------------------------------------------------------------------- #
# Thread-safety helper shared by in-memory backends
# --------------------------------------------------------------------------- #
class Locked:
    """Tiny mixin providing a re-entrant lock to in-memory backends."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    @property
    def lock(self) -> threading.RLock:
        return self._lock


__all__ = [
    "Broker",
    "Subscription",
    "VectorStore",
    "GraphStore",
    "MemoryStore",
    "LLMClient",
    "Encoder",
    "Locked",
    "Iterator",
]
