"""Windowing primitives and burst detection for the stream processor."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from datetime import datetime, timedelta

from kairos.core.events import Event


class TumblingWindow:
    """Fixed-size time windows keyed by an arbitrary grouping function."""

    def __init__(self, size: timedelta) -> None:
        self.size = size
        self._buckets: dict[tuple[str, datetime], list[Event]] = defaultdict(list)

    def _floor(self, ts: datetime) -> datetime:
        epoch = datetime(1970, 1, 1, tzinfo=ts.tzinfo)
        seconds = (ts - epoch).total_seconds()
        floored = int(seconds // self.size.total_seconds()) * int(self.size.total_seconds())
        return epoch + timedelta(seconds=floored)

    def add(self, event: Event, key: str) -> None:
        self._buckets[(key, self._floor(event.ts))].append(event)

    def windows(self, key: str | None = None) -> list[tuple[str, datetime, list[Event]]]:
        out = []
        for (k, start), events in self._buckets.items():
            if key is None or k == key:
                out.append((k, start, list(events)))
        return sorted(out, key=lambda w: w[1])

    def clear(self) -> None:
        self._buckets.clear()


class BurstDetector:
    """Z-score burst detector over per-key event counts.

    Maintains a rolling baseline of counts per key; a window whose count
    exceeds ``baseline + threshold * sigma`` is flagged as a burst and its
    severity is the mean event severity scaled by the z-score.
    """

    def __init__(self, history: int = 24, threshold: float = 2.0) -> None:
        self.history = history
        self.threshold = threshold
        self._counts: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=history))

    def keys(self) -> set[str]:
        """Keys with any recorded history."""
        return set(self._counts)

    def update(self, key: str, count: int, events: list[Event]) -> dict | None:
        """Feed one window's count; return a burst descriptor or None."""
        series = self._counts[key]
        baseline = sum(series) / len(series) if series else 0.0
        var = (
            sum((c - baseline) ** 2 for c in series) / len(series) if len(series) > 1 else 0.0
        )
        sigma = math.sqrt(var) if var > 0 else 1.0
        series.append(count)

        z = (count - baseline) / sigma if sigma > 0 else (count - baseline)
        if len(self._counts[key]) < 3 or z < self.threshold:
            return None
        mean_sev = sum(e.severity for e in events) / len(events) if events else 0.3
        return {
            "key": key,
            "count": count,
            "z_score": round(z, 2),
            "severity": round(min(1.0, mean_sev * (1 + z / 10)), 3),
            "events": events,
        }
