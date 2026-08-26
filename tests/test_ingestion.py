"""Ingestion: synthetic sources stay offline; pipeline fans out to topics."""

from __future__ import annotations

from kairos.core.events import Event, SourceType
from kairos.core.memory_backends import InMemoryBroker
from kairos.ingestion.pipeline import IngestionPipeline
from kairos.ingestion.sources import build_sources
from kairos.ingestion.sources.base import BaseSource


class _StubSource(BaseSource):
    name = "stub"
    topic = "raw.stub"

    def fetch_synthetic(self) -> list[Event]:
        return [Event(source=SourceType.RSS, title="stub event", severity=0.4)]

    def fetch_live(self) -> list[Event]:
        return []


def test_build_sources_offline_registry():
    sources = build_sources(synthetic=True)
    assert len(sources) >= 5
    topics = {s.topic for s in sources}
    assert len(topics) == len(sources), "one raw topic per adapter"


def test_every_source_emits_synthetic_events():
    for src in build_sources(synthetic=True):
        events = src.fetch()
        assert isinstance(events, list), src.topic
        for event in events:
            assert isinstance(event, Event)
            assert 0.0 <= event.severity <= 1.0


def test_pipeline_publishes_to_source_topic():
    broker = InMemoryBroker()
    pipe = IngestionPipeline(broker, sources=[_StubSource(synthetic=True)])
    batch = pipe.run_once()
    assert len(batch) == 1 and pipe.ingested == 1
    assert [e.id for e in broker.history("raw.stub")] == [batch[0].id]
    assert batch[0].ingested_at is not None


def test_pipeline_max_passes():
    broker = InMemoryBroker()
    pipe = IngestionPipeline(broker, sources=[_StubSource(synthetic=True)])
    pipe.run(interval=0.0, max_passes=2)
    assert pipe.ingested == 2
