"""Agent worker — consumes raw events and runs the orchestrator pipeline.

This is the streaming/agents deployment mode: each event pulled off the bus
goes through enrich → embed → graph → (severity-triggered) swarm assessment.
Pairs with :mod:`kairos.ingestion.worker` over the broker::

    python -m kairos.agents.worker --timeout 2.0
"""

from __future__ import annotations

import argparse
import logging

from kairos.core.registry import Registry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KAIROS agent worker")
    parser.add_argument("--topics", nargs="*", default=None,
                        help="raw topics to consume (default: all known sources)")
    parser.add_argument("--timeout", type=float, default=2.0,
                        help="poll timeout per topic, seconds")
    parser.add_argument("--max-events", type=int, default=None,
                        help="stop after N events (default: run forever)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log = logging.getLogger("kairos.agents")

    from kairos.orchestrator import Orchestrator
    from kairos.streaming.processor import RAW_TOPICS

    orch = Orchestrator(Registry.from_settings())
    topics = tuple(args.topics) if args.topics else RAW_TOPICS
    subs = [orch.registry.broker.subscribe(t) for t in topics]
    log.info("agent worker up (backend=%s, topics=%s)",
             orch.registry.settings.backend.value, ",".join(topics))

    processed = 0
    try:
        while args.max_events is None or processed < args.max_events:
            for topic, sub in zip(topics, subs, strict=True):
                event = sub.poll(timeout=args.timeout)
                if event is None:
                    continue
                result = orch.process(event)
                processed += 1
                log.info("%s %s -> assessed=%s", topic, event.id,
                         result.triggered_assessment)
    except KeyboardInterrupt:
        log.info("shutdown requested")
    finally:
        for sub in subs:
            sub.close()
        orch.registry.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
