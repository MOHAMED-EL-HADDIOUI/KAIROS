"""Unit tests for kairos.agents.worker CLI + run loop.

These tests don't stand up a real Orchestrator — they construct a lightweight
fake that exposes the same surface (`process(event) -> result with
.triggered_assessment`, `.registry.broker.subscribe(topic) -> sub with
.poll(timeout) -> event | None`, `.registry.close()`). The point of the
hardening pass is to make the CLI testable, not to retest the pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kairos.agents import worker
from kairos.agents.worker import build_parser, main, run_loop, shutdown
from kairos.core.events import Event, GeoPoint, SourceType

# -- fakes --------------------------------------------------------------------- #

@dataclass
class _FakeResult:
    triggered_assessment: bool


class _FakeSubscription:
    """Records poll calls; feeds back the events queued for it."""

    def __init__(self, queue: list, timeout_calls: list) -> None:
        self._queue = queue
        self._timeouts = timeout_calls
        self.closed = False

    def poll(self, timeout: float) -> Event | None:
        self._timeouts.append(timeout)
        if self._queue:
            return self._queue.pop(0)
        return None

    def close(self) -> None:
        self.closed = True


class _FakeBroker:
    def __init__(self) -> None:
        self.subscribed: list[str] = []

    def subscribe(self, topic: str) -> _FakeSubscription:
        self.subscribed.append(topic)
        return _FakeSubscription(queue=[], timeout_calls=[])


class _FakeRegistry:
    def __init__(self) -> None:
        self.broker = _FakeBroker()
        self.closed = False
        self.settings = SimpleNamespace(backend=SimpleNamespace(value="memory"))

    def close(self) -> None:
        self.closed = True


class _FakeOrchestrator:
    def __init__(self) -> None:
        self.registry = _FakeRegistry()
        self.processed: list[Event] = []

    def process(self, event: Event) -> _FakeResult:
        self.processed.append(event)
        return _FakeResult(triggered_assessment=(event.severity or 0) >= 0.5)


def _event(eid: str = "evt-1", severity: float = 0.7) -> Event:
    return Event(
        id=eid,
        source=SourceType.USGS,
        title="M6.8 quake off Taiwan",
        geo=GeoPoint(lat=22.9, lon=121.1, region="TW"),
        severity=severity,
    )


# -- build_parser -------------------------------------------------------------- #

def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.topics is None
    assert args.timeout == 2.0
    assert args.max_events is None
    assert args.log_level == "INFO"


def test_build_parser_accepts_known_log_levels():
    for lvl in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        args = build_parser().parse_args(["--log-level", lvl])
        assert args.log_level == lvl


def test_build_parser_rejects_non_numeric_timeout():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--timeout", "fast"])


def test_build_parser_rejects_invalid_log_level():
    """argparse must reject --log-level NOPE before main() does any work."""
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--log-level", "NOPE"])
    assert exc.value.code == 2  # argparse standard usage error


# -- main(): wiring ------------------------------------------------------------- #

def test_main_default_topics_subscribes_to_all_raw_topics(monkeypatch):
    """With no --topics, main() subscribes to kairos.streaming.processor.RAW_TOPICS."""
    from kairos.streaming.processor import RAW_TOPICS

    fake_orch = _FakeOrchestrator()
    with patch("kairos.orchestrator.Orchestrator", return_value=fake_orch):
        rc = main(["--max-events", "0"])

    assert rc == 0
    assert tuple(fake_orch.registry.broker.subscribed) == RAW_TOPICS
    assert fake_orch.registry.closed is True


def test_main_topics_arg_limits_subscription():
    fake_orch = _FakeOrchestrator()
    with patch("kairos.orchestrator.Orchestrator", return_value=fake_orch):
        rc = main(["--topics", "raw.usgs", "--max-events", "0"])

    assert rc == 0
    assert tuple(fake_orch.registry.broker.subscribed) == ("raw.usgs",)
    assert fake_orch.registry.closed is True


# -- _process_one(): per-event helper ------------------------------------------ #

def test_process_one_returns_zero_when_poll_returns_none():
    """An empty poll must not call orch.process and must not log an assessment."""
    from kairos.agents.worker import _process_one
    fake_orch = _FakeOrchestrator()
    sub = _FakeSubscription(queue=[], timeout_calls=[])
    rc = _process_one(fake_orch, "raw.usgs", sub, timeout=0.5)
    assert rc == 0
    assert fake_orch.processed == []


def test_process_one_returns_one_and_logs_when_event_returned(caplog):
    """An event from the poll goes through orch.process and is logged."""
    from kairos.agents.worker import _process_one
    fake_orch = _FakeOrchestrator()
    sub = _FakeSubscription(queue=[_event("evt-x", severity=0.2)], timeout_calls=[])
    with caplog.at_level(logging.INFO, logger="kairos.agents"):
        rc = _process_one(fake_orch, "raw.usgs", sub, timeout=0.5)
    assert rc == 1
    assert [e.id for e in fake_orch.processed] == ["evt-x"]
    # severity 0.2 < 0.5 -> assessed=False
    assert any("raw.usgs evt-x -> assessed=False" in r.getMessage() for r in caplog.records)


# -- run_loop(): event processing ---------------------------------------------- #

def test_run_loop_processes_events_until_max_events():
    """An event pre-queued on one subscription is consumed and forwarded to orch.process."""
    fake_orch = _FakeOrchestrator()
    sub = _FakeSubscription(queue=[_event("evt-1"), _event("evt-2")], timeout_calls=[])
    args = SimpleNamespace(timeout=0.0, max_events=2)

    processed = run_loop(fake_orch, ("raw.usgs",), [sub], args)

    assert processed == 2
    assert [e.id for e in fake_orch.processed] == ["evt-1", "evt-2"]
    # Each consumed event requires exactly one successful poll; no
    # wasteful extra polls are issued once max_events is reached.
    assert len(sub._timeouts) == 2


def test_run_loop_returns_zero_when_no_events_and_max_is_zero():
    fake_orch = _FakeOrchestrator()
    sub = _FakeSubscription(queue=[], timeout_calls=[])
    args = SimpleNamespace(timeout=0.0, max_events=0)

    processed = run_loop(fake_orch, ("raw.usgs",), [sub], args)

    assert processed == 0
    assert fake_orch.processed == []


def test_run_loop_passes_timeout_to_poll():
    fake_orch = _FakeOrchestrator()
    sub = _FakeSubscription(queue=[_event("e1")], timeout_calls=[])
    args = SimpleNamespace(timeout=1.25, max_events=1)

    run_loop(fake_orch, ("raw.usgs",), [sub], args)

    assert sub._timeouts == [1.25]


def test_run_loop_iterates_all_subscriptions_per_pass():
    """Each pass visits every (topic, sub) pair so no subscription starves."""
    fake_orch = _FakeOrchestrator()
    sub_a = _FakeSubscription(queue=[_event("a1"), _event("a2")], timeout_calls=[])
    sub_b = _FakeSubscription(queue=[_event("b1")], timeout_calls=[])
    args = SimpleNamespace(timeout=0.0, max_events=3)

    processed = run_loop(fake_orch, ("raw.usgs", "raw.noaa"), [sub_a, sub_b], args)

    assert processed == 3
    assert {e.id for e in fake_orch.processed} == {"a1", "a2", "b1"}
    # The while loop's exit check runs *between* passes, not after each sub.
    # Pass 1: sub_a -> a1, sub_b -> b1 (processed=2). Pass 2: sub_a -> a2
    # (processed=3) is consumed, then sub_b is polled again (returns None).
    # Next pass check sees 3 >= 3 and exits. So sub_b is polled twice.
    assert sub_a._timeouts == [0.0, 0.0]
    assert sub_b._timeouts == [0.0, 0.0]


# -- shutdown() ----------------------------------------------------------------- #

def test_shutdown_closes_all_subscriptions_and_registry():
    fake_orch = _FakeOrchestrator()
    sub_a = _FakeSubscription(queue=[], timeout_calls=[])
    sub_b = _FakeSubscription(queue=[], timeout_calls=[])

    shutdown(fake_orch, [sub_a, sub_b])

    assert sub_a.closed is True
    assert sub_b.closed is True
    assert fake_orch.registry.closed is True


# -- main() end-to-end with a real event ---------------------------------------- #

def test_main_processes_preexisting_event_and_logs_assessment(monkeypatch, caplog):
    """Pre-publish an event on raw.usgs, run main() with --max-events 1, verify it gets processed."""
    fake_orch = _FakeOrchestrator()
    sub_ref: dict[str, _FakeSubscription] = {}

    class _RecordingBroker(_FakeBroker):
        def subscribe(self, topic: str) -> _FakeSubscription:
            sub = super().subscribe(topic)
            sub_ref[topic] = sub
            return sub

    fake_orch.registry.broker = _RecordingBroker()
    # Queue one event before main() subscribes (the fake's subscribe is called
    # *before* run_loop, so we patch the sub to return our event on first poll).
    sentinel = _event("evt-sentinel", severity=0.7)
    real_sub = _FakeSubscription(queue=[sentinel], timeout_calls=[])
    sub_ref["__placeholder__"] = real_sub  # satisfy type-checkers; not used

    def _subscribe_replace(self, topic: str) -> _FakeSubscription:
        self.subscribed.append(topic)
        return real_sub

    with patch("kairos.orchestrator.Orchestrator", return_value=fake_orch):
        with patch.object(_FakeBroker, "subscribe", _subscribe_replace):
            with caplog.at_level(logging.INFO, logger="kairos.agents"):
                rc = main(["--topics", "raw.usgs", "--max-events", "1"])

    assert rc == 0
    assert [e.id for e in fake_orch.processed] == ["evt-sentinel"]
    # Worker should have logged both the "up" line and the per-event line.
    msgs = [r.getMessage() for r in caplog.records]
    assert any("agent worker up" in m for m in msgs)
    assert any("raw.usgs evt-sentinel -> assessed=True" in m for m in msgs)


# -- keyboard interrupt path --------------------------------------------------- #

def test_main_handles_keyboard_interrupt(monkeypatch, caplog):
    """Ctrl-C should be caught, subs/registry closed, return 0."""
    fake_orch = _FakeOrchestrator()

    def _raise_kb(_orch, _topics, _subs, _args):
        raise KeyboardInterrupt

    with patch("kairos.orchestrator.Orchestrator", return_value=fake_orch):
        with patch.object(worker, "run_loop", _raise_kb):
            with caplog.at_level(logging.INFO, logger="kairos.agents"):
                rc = main(["--topics", "raw.usgs"])

    assert rc == 0
    assert fake_orch.registry.closed is True
    assert any("shutdown requested" in r.getMessage() for r in caplog.records)


# -- module surface ------------------------------------------------------------- #

def test_module_exports():
    """Public surface is what AGENTS.md / README.md advertise."""
    for name in ("build_parser", "main", "run_loop", "shutdown"):
        assert hasattr(worker, name), f"missing public symbol: {name}"
    # _parse was a speculative helper added during the refactor; verify it
    # is NOT part of the public surface (caller would have to import
    # build_parser() themselves).
    assert not hasattr(worker, "_parse")
