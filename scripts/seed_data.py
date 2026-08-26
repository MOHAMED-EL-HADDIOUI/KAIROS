"""Seed the platform with synthetic events so the API has live data.

Run::

    python scripts/seed_data.py [--events 40] [--passes 2] [--assess]

Publishes synthetic-source events onto the raw topics, streams them through
the StreamProcessor (dedup/windows/bursts), and optionally runs full
orchestrator assessments. Memory mode populates only this process; with
KAIROS_BACKEND=docker the same events land in Kafka/Neo4j/Qdrant for the
deployed API to consume.
"""

from __future__ import annotations

import argparse

from kairos.config import Settings, override_settings
from kairos.core.registry import Registry
from kairos.ingestion.pipeline import IngestionPipeline
from kairos.ingestion.sources import build_sources
from kairos.orchestrator import Orchestrator
from kairos.streaming.processor import PROCESSED_TOPIC, StreamProcessor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=2,
                        help="ingestion passes over every source")
    parser.add_argument("--max-events", type=int, default=40,
                        help="cap on orchestrator-assessed events")
    parser.add_argument("--assess", action="store_true",
                        help="also run meta-agent assessments on severe events")
    args = parser.parse_args()

    settings = Settings.from_env()
    override_settings(settings)
    registry = Registry.from_settings(settings)
    try:
        pipeline = IngestionPipeline(registry.broker,
                                     sources=build_sources(synthetic=True))
        published: list = []
        for _ in range(max(1, args.passes)):
            published.extend(pipeline.run_once())
        print(f"published {len(published)} raw events across "
              f"{len({e.topic_key() for e in published})} topics")

        processor = StreamProcessor(registry.broker, vectors=registry.vectors,
                                    graph=registry.graph)
        processed = processor.drain(max_events=max(args.max_events * 4, 100))
        bursts = processor.flush_windows()
        print(f"stream processor: processed={processed} "
              f"duplicates={processor.duplicates} bursts={len(bursts)}")

        orch = Orchestrator(registry=registry, auto_assess=args.assess)
        count = 0
        for event in registry.broker.history(PROCESSED_TOPIC)[: args.max_events]:
            orch.process(event)
            count += 1
        status = orch.status()
        print(f"orchestrator: processed={count} "
              f"assessments={status.get('assessments', '?')} "
              f"alerts={status.get('alerts', '?')}")
        return 0
    finally:
        registry.close()


if __name__ == "__main__":
    raise SystemExit(main())
