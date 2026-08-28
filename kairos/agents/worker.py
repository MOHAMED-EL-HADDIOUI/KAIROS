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

__all__ = ["build_parser", "main", "run_loop", "shutdown"]

log = logging.getLogger("kairos.agents")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KAIROS agent worker")
    parser.add_argument("--topics", nargs="*", default=None,
                        help="raw topics to consume (default: all known sources)")
    parser.add_argument("--timeout", type=float, default=2.0,
                        help="poll timeout per topic, seconds")
    parser.add_argument("--max-events", type=int, default=None,
                        help="stop after N events (default: run forever)")
    parser.add_argument(
        "--log-level", default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        help="root logger level (default: INFO)",
    )
    return parser


def _resolve_topics(args: argparse.Namespace) -> tuple[str, ...]:
    from kairos.streaming.processor import RAW_TOPICS  # local to avoid heavy import at module load
    return tuple(args.topics) if args.topics else RAW_TOPICS


def _process_one(orch, topic: str, sub, timeout: float) -> int:
    """Poll one subscription, run any returned event through ``orch``.

    Returns 1 if an event was processed, 0 if the poll returned nothing.
    Logs the per-event line on success.
    """
    event = sub.poll(timeout=timeout)
    if event is None:
        return 0
    result = orch.process(event)
    log.info("%s %s -> assessed=%s", topic, event.id, result.triggered_assessment)
    return 1


def run_loop(orch, topics: tuple[str, ...], subs, args: argparse.Namespace) -> int:
    """Drain subscriptions until ``--max-events`` is hit or KeyboardInterrupt.

    Returns the number of events processed. Caller is responsible for
    ``shutdown(orch, subs)`` in a ``finally`` block.
    """
    processed = 0
    while args.max_events is None or processed < args.max_events:
        for topic, sub in zip(topics, subs, strict=True):
            processed += _process_one(orch, topic, sub, args.timeout)
    return processed


def shutdown(orch, subs) -> None:
    for sub in subs:
        sub.close()
    orch.registry.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    from kairos.orchestrator import Orchestrator  # local: heavy import

    orch = Orchestrator(Registry.from_settings())
    topics = _resolve_topics(args)
    subs = [orch.registry.broker.subscribe(t) for t in topics]
    log.info("agent worker up (backend=%s, topics=%s)",
             orch.registry.settings.backend.value, ",".join(topics))

    try:
        run_loop(orch, topics, subs, args)
    except KeyboardInterrupt:
        log.info("shutdown requested")
    finally:
        shutdown(orch, subs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
