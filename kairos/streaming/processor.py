"""Stream processor: consume raw topics -> dedup -> window -> detect -> sink.

This is the Python-native implementation of the Flink job's logic. It runs
in-process against any :class:`~kairos.core.interfaces.Broker` (memory or
Kafka) and implements the same stages as ``flink_job.py``:

1. Deduplication by event id (bounded LRU).
2. Tumbling-window aggregation grouped by region.
3. Burst detection on per-window counts (z-score vs rolling baseline).
4. Sinks: embeddings -> vector store, events -> graph store, bursts ->
   the ``stream.bursts`` topic for the anomaly/analytics layer.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from datetime import timedelta

from kairos.core.events import Event, utcnow
from kairos.core.interfaces import Broker, GraphStore, VectorStore
from kairos.streaming.windows import BurstDetector, TumblingWindow

log = logging.getLogger("kairos.streaming")

RAW_TOPICS = ("raw.gdelt", "raw.noaa", "raw.usgs", "raw.rss", "raw.finance", "raw.social")
BURST_TOPIC = "stream.bursts"
PROCESSED_TOPIC = "stream.events"


class _LRUDedup:
    def __init__(self, capacity: int = 4096) -> None:
        self._seen: OrderedDict[str, None] = OrderedDict()
        self.capacity = capacity

    def is_duplicate(self, event_id: str) -> bool:
        if event_id in self._seen:
            self._seen.move_to_end(event_id)
            return True
        self._seen[event_id] = None
        if len(self._seen) > self.capacity:
            self._seen.popitem(last=False)
        return False


class StreamProcessor:
    def __init__(
        self,
        broker: Broker,
        vectors: VectorStore | None = None,
        graph: GraphStore | None = None,
        window_size: timedelta = timedelta(minutes=5),
        burst_threshold: float = 2.0,
        topics: tuple[str, ...] = RAW_TOPICS,
    ) -> None:
        self.broker = broker
        self.vectors = vectors
        self.graph = graph
        self.topics = topics
        self.dedup = _LRUDedup()
        self.windows = TumblingWindow(window_size)
        self.bursts = BurstDetector(threshold=burst_threshold)
        self.processed = 0
        self.duplicates = 0
        self.burst_count = 0

    # -- sinks -------------------------------------------------------------

    def _sink_event(self, event: Event) -> None:
        """Push an enriched event to the vector store and the event graph."""
        if self.vectors is not None:
            payload = {"region": event.region_key(), "source": event.source.value}
            if event.embedding is not None:
                self.vectors.upsert(event.id, event.embedding, payload)
        if self.graph is not None:
            self.graph.add_node(
                event.id,
                "Event",
                title=event.title,
                ts=event.ts.isoformat(),
                severity=event.severity,
                source=event.source.value,
            )
            for ent in event.entities:
                self.graph.add_node(ent, "Entity")
                self.graph.add_edge(event.id, ent, "MENTIONS")
            if event.geo and event.geo.region:
                self.graph.add_node(event.geo.region, "Region")
                self.graph.add_edge(event.id, event.geo.region, "LOCATED_IN")

    # -- processing stages ---------------------------------------------------

    def process(self, event: Event) -> Event | None:
        """Run one event through the pipeline; returns it if not deduped."""
        if self.dedup.is_duplicate(event.id):
            self.duplicates += 1
            return None
        self._sink_event(event)
        self.broker.publish(PROCESSED_TOPIC, event)
        self.processed += 1

        key = event.region_key()
        self.windows.add(event, key)
        return event

    def flush_windows(self) -> list[dict]:
        """Close all windows, run burst detection, return fired bursts."""
        fired: list[dict] = []
        windows = self.windows.windows()
        self.windows.clear()
        active_keys: set[str] = set()
        for key, start, events in windows:
            active_keys.add(key)
            burst = self.bursts.update(key, len(events), events)
            if burst is None:
                continue
            self.burst_count += 1
            record = {
                "type": "burst",
                "key": burst["key"],
                "window_start": start.isoformat(),
                "count": burst["count"],
                "z_score": burst["z_score"],
                "severity": burst["severity"],
                "event_ids": [e.id for e in burst["events"]],
                "detected_at": utcnow().isoformat(),
            }
            self.broker.publish(BURST_TOPIC, record)
            fired.append(record)
            log.info("burst detected on %s: %d events, z=%.2f", key, burst["count"], burst["z_score"])
        # Sparse streams: keys with no events this flush still count as 0 so
        # their baselines stay honest.
        for key in self.bursts.keys() - active_keys:
            self.bursts.update(key, 0, [])
        return fired

    def drain(self, max_events: int | None = None) -> int:
        """Consume everything already buffered on the raw topics.

        Batch-style: reads each topic's history (subscribers only see live
        tail events, mirroring Kafka's latest-offset semantics). Processes
        events into the current windows but does NOT flush — call
        :meth:`flush_windows` explicitly to close windows and surface bursts.
        Returns the number of newly-processed (non-duplicate) events.
        """
        consumed = 0
        for topic in self.topics:
            for event in self.broker.history(topic):
                if max_events is not None and consumed >= max_events:
                    return consumed
                if isinstance(event, Event) and self.process(event) is not None:
                    consumed += 1
        return consumed

    def run(self, flush_every: int = 50, max_events: int | None = None) -> None:
        """Continuous loop: process events, flush windows periodically."""
        subs = [self.broker.subscribe(t) for t in self.topics]
        since_flush = 0
        consumed = 0
        try:
            while True:
                for sub in subs:
                    event = sub.poll(timeout=0.1)
                    if event is None or not isinstance(event, Event):
                        continue
                    self.process(event)
                    since_flush += 1
                    consumed += 1
                    if max_events is not None and consumed >= max_events:
                        self.flush_windows()
                        return
                if since_flush >= flush_every:
                    self.flush_windows()
                    since_flush = 0
        except KeyboardInterrupt:  # pragma: no cover - interactive
            self.flush_windows()
        finally:
            for sub in subs:
                sub.close()
