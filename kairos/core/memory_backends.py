"""Dependency-free in-memory implementations of the core interfaces.

These power ``KAIROS_BACKEND=memory``: the test-suite, the offline demo and
any developer laptop without Docker. Semantics intentionally mirror the real
stack closely enough that swapping backends changes no behaviour downstream.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from kairos.core.events import Event
from kairos.core.interfaces import Broker, Locked, MemoryStore, Subscription, VectorStore


# --------------------------------------------------------------------------- #
# Broker
# --------------------------------------------------------------------------- #
class _MemorySubscription(Subscription):
    def __init__(self, broker: InMemoryBroker, topic: str, start: int) -> None:
        self._broker = broker
        self._topic = topic
        self._pos = start
        self._closed = False

    def poll(self, timeout: float | None = None) -> Event | None:
        if self._closed:
            return None
        with self._broker.cond:
            log = self._broker._logs.get(self._topic, [])
            if self._pos >= len(log):
                self._broker.cond.wait(timeout)
                log = self._broker._logs.get(self._topic, [])
            if self._pos < len(log):
                event = log[self._pos]
                self._pos += 1
                return event
            return None

    def close(self) -> None:
        self._closed = True


class InMemoryBroker(Broker, Locked):
    """Append-only per-topic logs with condition-variable notifications."""

    def __init__(self) -> None:
        Locked.__init__(self)
        self._logs: dict[str, list[Event]] = {}
        self.cond = threading.Condition(self._lock)

    def publish(self, topic: str, event: Event) -> None:
        with self.cond:
            self._logs.setdefault(topic, []).append(event)
            self.cond.notify_all()

    def subscribe(self, topic: str) -> Subscription:
        with self.lock:
            return _MemorySubscription(self, topic, len(self._logs.get(topic, [])))

    def history(self, topic: str) -> list[Event]:
        with self.lock:
            return list(self._logs.get(topic, []))

    def topics(self) -> list[str]:
        with self.lock:
            return sorted(self._logs)


# --------------------------------------------------------------------------- #
# Vector store
# --------------------------------------------------------------------------- #
class InMemoryVectorStore(VectorStore, Locked):
    """Exact cosine-similarity search over numpy arrays."""

    def __init__(self) -> None:
        Locked.__init__(self)
        self._ids: list[str] = []
        self._vectors: list[np.ndarray] = []
        self._meta: list[dict] = []

    def upsert(self, id: str, vector: list[float], metadata: dict | None = None) -> None:
        vec = np.asarray(vector, dtype=np.float32)
        with self.lock:
            if id in self._ids:  # upsert semantics
                i = self._ids.index(id)
                self._vectors[i] = vec
                self._meta[i] = metadata or self._meta[i]
            else:
                self._ids.append(id)
                self._vectors.append(vec)
                self._meta.append(metadata or {})

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[tuple[str, float, dict]]:
        q = np.asarray(vector, dtype=np.float32)
        qn = np.linalg.norm(q)
        with self.lock:
            results: list[tuple[str, float, dict]] = []
            for i, vec in enumerate(self._vectors):
                if metadata_filter and not all(
                    self._meta[i].get(k) == v for k, v in metadata_filter.items()
                ):
                    continue
                n = np.linalg.norm(vec)
                score = float(np.dot(q, vec) / (qn * n)) if qn > 0 and n > 0 else 0.0
                results.append((self._ids[i], score, dict(self._meta[i])))
        results.sort(key=lambda r: r[1], reverse=True)
        return results[:top_k]

    def count(self) -> int:
        with self.lock:
            return len(self._ids)


# --------------------------------------------------------------------------- #
# KV memory
# --------------------------------------------------------------------------- #
class InMemoryKV(MemoryStore, Locked):
    def __init__(self) -> None:
        Locked.__init__(self)
        self._data: dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        with self.lock:
            self._data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        with self.lock:
            return self._data.get(key, default)

    def append(self, key: str, value: Any) -> None:
        with self.lock:
            self._data.setdefault(key, [])
            if not isinstance(self._data[key], list):
                self._data[key] = [self._data[key]]
            self._data[key].append(value)

    def keys(self, prefix: str = "") -> list[str]:
        with self.lock:
            return sorted(k for k in self._data if k.startswith(prefix))
