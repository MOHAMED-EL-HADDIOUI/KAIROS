"""Ingestion worker — pulls from the source adapters and publishes to the bus.

Runs forever by default (``--max-passes`` bounds it for smoke runs). Without
``--live`` it uses the offline synthetic sources so containers can start with
zero network access::

    python -m kairos.ingestion.worker --interval 30
"""

from __future__ import annotations

import argparse
import logging

from kairos.core.registry import Registry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KAIROS ingestion worker")
    parser.add_argument("--interval", type=float, default=30.0,
                        help="seconds between source polls")
    parser.add_argument("--max-passes", type=int, default=None,
                        help="stop after N passes (default: run forever)")
    parser.add_argument("--live", action="store_true",
                        help="use real HTTP sources instead of the synthetic feed")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log = logging.getLogger("kairos.ingest")

    registry = Registry.from_settings()
    from kairos.ingestion.pipeline import IngestionPipeline
    from kairos.ingestion.sources import build_sources

    pipeline = IngestionPipeline(registry.broker, build_sources(synthetic=not args.live))
    log.info("ingestion worker up (backend=%s, live=%s)",
             registry.settings.backend.value, args.live)
    try:
        pipeline.run(interval=args.interval, max_passes=args.max_passes)
    except KeyboardInterrupt:
        log.info("shutdown requested")
    finally:
        registry.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
