"""QA harness for the agent worker (drives the real CLI as a subprocess).

Mirrors the manual QA procedure from the story spec. The agent worker's
in-process event injection is brittle (memory broker is per-process), so
this script drives the *external* interface from a shell, with one exception:

  - Step 5 (end-to-end event flow) drives the unit test
    ``test_main_processes_preexisting_event_and_logs_assessment`` as a
    subprocess, which is the only way to share in-memory broker state with
    the worker from outside the process. The other steps drive the actual
    CLI as an operator would.

Steps:

  1. `--max-events 0` with no topics → exits 0, logs the default topic list.
  2. `--topics raw.usgs raw.noaa --max-events 0` → exits 0, logs only those.
  3. `--timeout not-a-number` → argparse rejects (exit 2, usage on stderr).
  4. `--log-level NOPE` → argparse rejects (exit 2, usage on stderr).
  5. The end-to-end event-flow test passes.

Run with:  KAIROS_BACKEND=memory python scripts/qa_worker.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV_BASE = {**os.environ, "KAIROS_BACKEND": "memory", "PYTHONPATH": str(REPO)}
RAW_TOPICS_DEFAULT = ("raw.gdelt", "raw.noaa", "raw.usgs", "raw.rss",
                      "raw.finance", "raw.social")


def _run(args: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "kairos.agents.worker", *args],
        env=ENV_BASE, cwd=str(REPO), capture_output=True, text=True, timeout=timeout,
    )


def step(name: str, ok: bool, detail: str = "") -> bool:
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}")
    if detail and not ok:
        for line in textwrap.indent(detail, "         ").splitlines():
            print(line)
    return ok


def check_default_startup() -> bool:
    print("\nQA step 1: default startup subscribes to all known raw topics")
    proc = _run(["--max-events", "0"])
    ok = step("exit code 0", proc.returncode == 0,
              f"returncode={proc.returncode}\nstderr={proc.stderr[-500:]}")
    expected = "agent worker up (backend=memory, topics=" + ",".join(RAW_TOPICS_DEFAULT) + ")"
    ok &= step(
        "logs default topic list",
        expected in proc.stderr,
        f"expected substring: {expected!r}\n  got stderr tail: {proc.stderr[-500:]}",
    )
    return ok


def check_topics_arg() -> bool:
    print("\nQA step 2: --topics limits subscription to the requested topics only")
    proc = _run(["--topics", "raw.usgs", "raw.noaa", "--max-events", "0"])
    ok = step("exit code 0", proc.returncode == 0,
              f"returncode={proc.returncode}\nstderr={proc.stderr[-500:]}")
    expected = "topics=raw.usgs,raw.noaa"
    ok &= step(
        "logs only the requested topic set",
        expected in proc.stderr,
        f"expected substring: {expected!r}\n  got stderr tail: {proc.stderr[-500:]}",
    )
    # And it must NOT log any of the other raw topics.
    leaked = [t for t in RAW_TOPICS_DEFAULT if t not in ("raw.usgs", "raw.noaa")
              and "topics=" in proc.stderr and t in proc.stderr]
    ok &= step(
        "no other topics leak into the log line",
        not leaked,
        f"unexpected topics found: {leaked}",
    )
    return ok


def check_invalid_timeout() -> bool:
    print("\nQA step 3: --timeout fast is rejected by argparse (exit 2, usage on stderr)")
    proc = _run(["--timeout", "not-a-number", "--max-events", "0"])
    ok = step("exit code 2 (argparse usage error)",
              proc.returncode == 2,
              f"returncode={proc.returncode}\nstderr={proc.stderr[-500:]}")
    ok &= step(
        "stderr mentions --timeout",
        "--timeout" in proc.stderr,
        f"stderr tail: {proc.stderr[-500:]}",
    )
    return ok


def check_invalid_log_level() -> bool:
    print("\nQA step 4: --log-level NOPE is rejected by argparse (exit 2)")
    proc = _run(["--log-level", "NOPE", "--max-events", "0"])
    ok = step(
        "exit code 2 (argparse usage error)",
        proc.returncode == 2,
        f"returncode={proc.returncode}\nstderr={proc.stderr[-500:]}",
    )
    ok &= step(
        "stderr mentions --log-level",
        "--log-level" in proc.stderr,
        f"stderr tail: {proc.stderr[-500:]}",
    )
    return ok


def check_end_to_end_event_flow() -> bool:
    """The harder path from the spec: a pre-published event must be consumed
    and logged with `assessed=<bool>`. The in-memory broker is per-process,
    so we drive the test that proves this behavior as a subprocess instead of
    trying to share state across a CLI invocation.

    The specific test is
    ``tests/test_agents_worker.py::test_main_processes_preexisting_event_and_logs_assessment``.
    """
    print("\nQA step 5: pre-published event is consumed and logged (via the test that proves it)")
    target = "tests/test_agents_worker.py::test_main_processes_preexisting_event_and_logs_assessment"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", target, "-q", "--no-header"],
        env=ENV_BASE, cwd=str(REPO), capture_output=True, text=True, timeout=60,
    )
    ok = step(
        "the end-to-end test passes",
        proc.returncode == 0,
        f"returncode={proc.returncode}\nstdout tail: {proc.stdout[-500:]}\nstderr tail: {proc.stderr[-500:]}",
    )
    return ok


def main() -> int:
    print("Running QA procedure for kairos.agents.worker")
    print(f"  repo: {REPO}")
    print(f"  python: {sys.executable}")

    results = [
        check_default_startup(),
        check_topics_arg(),
        check_invalid_timeout(),
        check_invalid_log_level(),
        check_end_to_end_event_flow(),
    ]
    passed = sum(1 for r in results if r)
    total = len(results)
    print(f"\nQA: {passed}/{total} steps passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
