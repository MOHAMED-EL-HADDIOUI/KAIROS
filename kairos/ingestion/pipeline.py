"""Ingestion pipeline: sources -> normalisation -> broker topics.

The pipeline owns the polling loop. Each adapter publishes to its own raw
topic (``raw.gdelt`` …) so downstream processors can subscribe selectively.
"""

from __future__ import annotations

import logging
import time

from kairos.core.events import Event, utcnow
from kairos.core.interfaces import Broker
from kairos.ingestion.sources import BaseSource, build_sources

log = logging.getLogger("kairos.ingestion")


class IngestionPipeline:
    def __init__(self, broker: Broker, sources: list[BaseSource] | None = None) -> None:
        self.broker = broker
        self.sources = sources if sources is not None else build_sources(synthetic=True)
        self.ingested = 0

    def run_once(self) -> list[Event]:
        """One polling pass over every source; returns the emitted events."""
        batch: list[Event] = []
        for source in self.sources:
            for event in source.fetch():
                event.ingested_at = utcnow()
                self.broker.publish(source.topic, event)
                batch.append(event)
                self.ingested += 1
        log.info("ingestion pass complete: %d events published", len(batch))
        return batch

    def run(self, interval: float = 60.0, max_passes: int | None = None) -> None:
        """Blocking polling loop; Ctrl-C or ``max_passes`` stops it."""
        passes = 0
        while True:
            self.run_once()
            passes += 1
            if max_passes is not None and passes >= max_passes:
                break
            time.sleep(interval)
