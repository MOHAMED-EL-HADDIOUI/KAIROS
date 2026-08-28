"""Run the full code-quality gauntlet.

Windows-friendly equivalent of `make quality` (the Makefile target assumes
Git Bash / WSL, which isn't always available). Runs each gate in order;
exits 0 on full pass, 1 on the first gate that fails. The output of each
gate is streamed so a regression points to the broken step immediately.

Gates (must all pass for exit 0):

  1. ruff        -- `ruff check kairos/ tests/`
  2. unit        -- `pytest -q` with KAIROS_BACKEND=memory
  3. crap        -- CRAP score on gauntlet-hardened modules (see below)
  4. deps        -- `check_deps.py --rules deps_rules.json`
  5. qa-worker   -- `scripts/qa_worker.py` (CLI + end-to-end test)

Run with:  python scripts/quality.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHONPATH = str(REPO)
GAUNTLET_MODULES = ("kairos/agents/worker.py",)
CRAP_THRESHOLD = 6

ENV = {**os.environ, "PYTHONPATH": PYTHONPATH, "KAIROS_BACKEND": "memory"}


def _run(label: str, args: list[str], cwd: Path | None = None) -> int:
    print(f"\n>>> {label}")
    print("    " + " ".join(args))
    proc = subprocess.run(args, cwd=str(cwd or REPO), env=ENV)
    return proc.returncode


def main() -> int:
    py = sys.executable
    gates: list[tuple[str, list[str]]] = [
        ("ruff",         [py, "-m", "ruff", "check", "kairos/", "tests/"]),
        ("unit",         [py, "-m", "pytest", "-q", "--no-header"]),
        ("coverage",     [py, "-m", "coverage", "run", "--source=kairos", "-m",
                          "pytest", "-q", "--no-header"]),
        ("crap",         None),  # filled below
        ("deps",         [py, ".claude/skills/code-quality-gauntlet/scripts/check_deps.py",
                          "--rules", "deps_rules.json"]),
        ("qa-worker",    [py, "scripts/qa_worker.py"]),
    ]

    for label, args in gates:
        if label == "coverage":
            rc = _run(label, args)
            if rc != 0:
                return _fail(label, rc)
            # coverage.json is the input to the crap gate.
            subprocess.run([py, "-m", "coverage", "json", "-o", "coverage.json", "-q"],
                           cwd=str(REPO), env=ENV)
            continue
        if label == "crap":
            script = REPO / ".claude" / "skills" / "code-quality-gauntlet" / "scripts" / "crap_score.py"
            for mod in GAUNTLET_MODULES:
                rc = _run(
                    f"crap[{mod}]",
                    [py, str(script), mod, "--coverage", "coverage.json",
                     "--threshold", str(CRAP_THRESHOLD)],
                )
                if rc != 0:
                    return _fail(f"crap[{mod}]", rc)
            continue
        rc = _run(label, args)  # type: ignore[arg-type]
        if rc != 0:
            return _fail(label, rc)

    print("\nquality: all gates green.")
    return 0


def _fail(label: str, rc: int) -> int:
    print(f"\nquality: FAILED at gate '{label}' (exit {rc})")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
