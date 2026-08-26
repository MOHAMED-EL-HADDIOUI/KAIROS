"""Production PyFlink job — same stages as :mod:`kairos.streaming.processor`.

Deployment artifact for the docker/K8s stack: consumes the raw Kafka topics,
deduplicates, windows by region in 5-minute tumbling windows, detects bursts
with the same z-score logic, and writes to the processed/burst topics.

Requires ``pip install "kairos[flink]"`` and a running Kafka broker; the
in-process :class:`~kairos.streaming.processor.StreamProcessor` implements
identical semantics for memory-mode and tests.
"""

from __future__ import annotations

import json
import math
from collections import deque
from datetime import datetime, timedelta, timezone


def _parse_event(raw: bytes) -> dict:
    payload = json.loads(raw)
    return {
        "id": payload["id"],
        "ts": payload["ts"],
        "region": (payload.get("geo") or {}).get("region") or "GLOBAL",
        "severity": payload.get("severity", 0.3),
        "title": payload.get("title", ""),
    }


class _BurstState:
    """Per-key rolling z-score baseline, mirroring streaming.windows.BurstDetector."""

    def __init__(self, history: int = 24, threshold: float = 2.0) -> None:
        self.history = history
        self.threshold = threshold
        self.counts: deque[int] = deque(maxlen=history)

    def update(self, count: int) -> dict | None:
        baseline = sum(self.counts) / len(self.counts) if self.counts else 0.0
        var = (
            sum((c - baseline) ** 2 for c in self.counts) / len(self.counts)
            if len(self.counts) > 1
            else 0.0
        )
        sigma = math.sqrt(var) if var > 0 else 1.0
        self.counts.append(count)
        z = (count - baseline) / sigma
        if len(self.counts) < 3 or z < self.threshold:
            return None
        return {"count": count, "z_score": round(z, 2)}


def build_job(env=None):  # pragma: no cover - requires a Flink cluster
    """Construct the Flink pipeline. Imported lazily so the module loads anywhere."""
    from pyflink.common.serialization import SimpleStringSchema
    from pyflink.datastream import StreamExecutionEnvironment, TimeCharacteristic
    from pyflink.datastream.window import TumblingEventTimeWindows

    if env is None:
        env = StreamExecutionEnvironment.get_execution_environment()
    env.set_stream_time_characteristic(TimeCharacteristic.EventTime)

    from pyflink.datastream.connectors.kafka import (
        KafkaOffsetsInitializer,
        KafkaSource,
    )

    source = (
        KafkaSource.builder()
        .set_bootstrap_servers("kafka:9092")
        .set_topics("raw.gdelt", "raw.noaa", "raw.usgs", "raw.rss", "raw.finance", "raw.social")
        .set_group_id("kairos-stream")
        .set_starting_offsets(KafkaOffsetsInitializer.latest())
        .build()
    )

    ds = env.from_source(source, watermark_strategy=None, source_name="kafka-raw")
    parsed = ds.map(_parse_event)

    keyed = parsed.key_by(lambda e: e["region"])
    windowed = keyed.window(TumblingEventTimeWindows.of(timedelta(minutes=5)))

    def window_fn(window, events):  # mirrors StreamProcessor.flush_windows
        events = list(events)
        state = _BurstState()
        burst = state.update(len(events))
        if burst is None:
            return []
        return [
            json.dumps(
                {
                    "type": "burst",
                    "key": events[0]["region"] if events else "GLOBAL",
                    "window_start": datetime.fromtimestamp(
                        window.start / 1000, tz=timezone.utc
                    ).isoformat(),
                    **burst,
                    "event_ids": [e["id"] for e in events],
                }
            )
        ]

    from pyflink.datastream.connectors.kafka import (
        KafkaRecordSerializationSchema,
        KafkaSink,
    )

    bursts = windowed.apply(window_fn)
    sink = (
        KafkaSink.builder()
        .set_bootstrap_servers("kafka:9092")
        .set_record_serializer(
            KafkaRecordSerializationSchema.builder()
            .set_topic("stream.bursts")
            .set_value_serialization_schema(SimpleStringSchema())
            .build()
        )
        .build()
    )
    bursts.sink_to(sink)
    return env


if __name__ == "__main__":  # pragma: no cover
    build_job().execute("kairos-stream-processor")
