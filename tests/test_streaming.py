"""Streaming: tumbling windows, burst detection, dedup processor plumbing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from kairos.core.events import Event, GeoPoint, SourceType
from kairos.streaming.processor import BURST_TOPIC, PROCESSED_TOPIC, StreamProcessor
from kairos.streaming.windows import BurstDetector, TumblingWindow

_FIXED = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def _event(idx: str, region: str = "TW", ts: datetime | None = None) -> Event:
    return Event(
        source=SourceType.RSS,
        title=f"stream event {idx}",
        geo=GeoPoint(region=region),
        ts=ts or _FIXED,
    )


def test_tumbling_window_buckets_by_floor():
    window = TumblingWindow(timedelta(minutes=5))
    for offset in (0, 60, 299):
        window.add(_event(str(offset), ts=_FIXED + timedelta(seconds=offset)), "TW")
    window.add(_event("next", ts=_FIXED + timedelta(minutes=5)), "TW")
    buckets = window.windows("TW")
    assert [len(events) for _, _, events in buckets] == [3, 1]
    window.clear()
    assert window.windows() == []


def test_burst_detector_needs_baseline_then_fires():
    detector = BurstDetector(history=10, threshold=2.0)
    assert detector.update("TW", 2, []) is None
    assert detector.update("TW", 2, []) is None
    assert detector.update("TW", 2, []) is None
    burst = detector.update("TW", 12, [_event(str(i)) for i in range(4)])
    assert burst is not None
    assert burst["count"] == 12 and burst["z_score"] >= 2.0
    assert 0.0 <= burst["severity"] <= 1.0
    assert "TW" in detector.keys()


def test_processor_dedupes_and_sinks(registry):
    processor = StreamProcessor(
        registry.broker, vectors=registry.vectors, graph=registry.graph
    )
    event = _event("1")
    event.entities = ["Kaohsiung Port"]
    assert processor.process(event) is not None
    assert processor.process(event) is None
    assert (processor.processed, processor.duplicates) == (1, 1)
    assert registry.graph.get_node(event.id) is not None
    processed = registry.broker.history(PROCESSED_TOPIC)
    assert [e.id for e in processed] == [event.id]


def test_drain_consumes_raw_history(registry):
    processor = StreamProcessor(registry.broker)
    topic = sorted(processor.topics)[0]
    queued = [_event(str(i)) for i in range(3)]
    for event in queued:
        registry.broker.publish(topic, event)
    assert processor.drain(max_events=2) == 2
    assert processor.drain() == 1
    assert processor.processed == 3


def test_flush_windows_surfaces_bursts(registry):
    processor = StreamProcessor(registry.broker)
    fired_last: list[dict] = []
    for count in (2, 2, 2, 12):  # three baseline flushes, then a spike
        for i in range(count):
            processor.process(_event(f"{count}-{i}"))
        fired_last = processor.flush_windows()
    assert fired_last, "expected a burst once the baseline is established"
    record = fired_last[0]
    assert record["type"] == "burst" and record["count"] == 12
    bursts = registry.broker.history(BURST_TOPIC)
    assert bursts and bursts[-1]["key"] == record["key"]
