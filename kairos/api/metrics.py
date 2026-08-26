"""Minimal Prometheus text-format metrics — zero external dependency.

A single process-wide :data:`METRICS` registry with counters and histogram
observations, rendered by :meth:`MetricStore.render` in the Prometheus
exposition format (``GET /metrics``). Deliberately tiny; swap in
``prometheus_client`` if richer semantics (gauges, summaries) are needed.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable

__all__ = ["DEFAULT_BUCKETS", "METRICS", "MetricStore"]

#: default histogram buckets (seconds) — Prometheus convention
DEFAULT_BUCKETS: tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5,
    0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
)

Labels = dict[str, str]


def _key(labels: Labels | None) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((labels or {}).items()))


def _series(name: str, items: tuple[tuple[str, str], ...]) -> str:
    if not items:
        return name
    body = ",".join(f'{k}="{v}"' for k, v in items)
    return f"{name}{{{body}}}"


def _merge(items: tuple[tuple[str, str], ...], extra: Labels) -> tuple[tuple[str, str], ...]:
    merged = dict(items)
    merged.update(extra)
    return _key(merged)


class MetricStore:
    """Counters + fixed-bucket histograms, thread-safe, label-aware."""

    def __init__(self, buckets: Iterable[float] = DEFAULT_BUCKETS) -> None:
        self._buckets = sorted(float(b) for b in buckets)
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple], float] = {}
        self._histograms: dict[tuple[str, tuple], dict] = {}
        self._meta: dict[str, tuple[str, str]] = {}  # base name -> (type, help)

    # -- writes -------------------------------------------------------------- #
    def declare(self, name: str, mtype: str, help_text: str = "") -> None:
        with self._lock:
            self._meta.setdefault(name, (mtype, help_text or name.replace("_", " ")))

    def inc(self, name: str, labels: Labels | None = None, amount: float = 1.0) -> None:
        """Increment a counter series by ``amount``."""
        self.declare(name, "counter")
        with self._lock:
            k = (name, _key(labels))
            self._counters[k] = self._counters.get(k, 0.0) + float(amount)

    def observe(self, name: str, value: float, labels: Labels | None = None) -> None:
        """Record one observation into a histogram series."""
        self.declare(name, "histogram")
        with self._lock:
            h = self._histograms.setdefault(
                (name, _key(labels)),
                {"counts": [0] * len(self._buckets), "sum": 0.0},
            )
            value = float(value)
            for i, bound in enumerate(self._buckets):
                if value <= bound:
                    h["counts"][i] += 1
            h["sum"] += value

    # -- reads ---------------------------------------------------------------- #
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "meta": dict(self._meta),
                "buckets": list(self._buckets),
                "counters": list(self._counters.items()),
                "histograms": [(k, v.copy()) for k, v in self._histograms.items()],
            }

    def render(self) -> str:
        """Prometheus text exposition of every recorded metric."""
        snap = self.snapshot()
        lines: list[str] = []
        for name, (mtype, help_text) in sorted(snap["meta"].items()):
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {mtype}")
            if mtype == "counter":
                for (base, items), value in sorted(snap["counters"]):
                    if base == name:
                        lines.append(f"{_series(base, items)} {value}")
            else:
                buckets = snap["buckets"]
                for (base, items), h in sorted(snap["histograms"]):
                    if base != name:
                        continue
                    cum = 0
                    for bound, count in zip(buckets, h["counts"], strict=True):
                        cum += count
                        lines.append(
                            f"{_series(f'{base}_bucket', _merge(items, {'le': bound}))} {cum}"
                        )
                    total = sum(h["counts"])
                    lines.append(
                        f"{_series(f'{base}_bucket', _merge(items, {'le': '+Inf'}))} {total}"
                    )
                    lines.append(f"{_series(f'{base}_sum', items)} {h['sum']:.6f}")
                    lines.append(f"{_series(f'{base}_count', items)} {total}")
        return "\n".join(lines) + "\n"


#: process-wide registry used by the API middleware and handlers
METRICS = MetricStore()
