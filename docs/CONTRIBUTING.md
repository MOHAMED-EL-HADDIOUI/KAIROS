# Contributing

Thanks for helping build KAIROS! This guide covers the development workflow
and the conventions the codebase follows.

## Setup

```bash
git clone <your-fork>
cd kairos
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest          # should be fully green with no services running
```

Optional extras: `pip install -e ".[all]"` (Kafka/Neo4j/Qdrant/Redis clients),
`".[torch]"` (neural encoders), `".[serve]"` (uvicorn).

## Everyday commands

| Command | What it does |
|---|---|
| `make test` | ruff + full pytest suite (memory mode) |
| `pytest tests/test_prediction.py -q` | one file |
| `pytest tests/test_api.py::test_simulate_endpoint -q` | one test |
| `make lint` | `ruff check kairos/ tests/` |
| `make demo` | staged end-to-end scenario |
| `make seed` | push synthetic events through the pipeline |
| `make serve` | local API on :8000 |
| `make up` / `make down` | docker compose stack |
| `make dashboard-dev` | vite dev server for the UI |

## Ground rules

1. **Everything must pass offline.** The suite runs in memory mode on CI with
   no network and no Docker. If your feature needs a real backend, guard the
   integration path behind the existing interface and unit-test against the
   memory implementation.
2. **Determinism.** Any randomness takes a seed from `Settings.seed`.
   Never call unseeded module-level RNG in library code.
3. **Simulation assertions are distributional.** Don't assert exact floats
   from Monte Carlo output; assert theory-derived bounds so tests hold for both
   the Python and Rust kernels.
4. **Style.** `ruff` with `E,F,I,UP,B` rules, line length 100, target py310.
   Run `ruff check --fix` before pushing; keep imports sorted.
5. **Typing.** Public functions carry annotations; pydantic models for all
   cross-boundary data (events, extractions, assessments, alerts).
6. **Tests live next to behavior.** New module → new `tests/test_<area>.py`;
   bug fix → regression test first.

## Adding a source adapter

Subclass `BaseSource` (`kairos/ingestion/sources/base.py`):

```python
class MySource(BaseSource):
    name = "mysource"
    topic = "raw.mysource"

    def fetch_live(self) -> list[Event]:
        payload = self._http_get_json("https://example.com/feed")
        return [self._to_event(item) for item in payload["items"]]

    def fetch_synthetic(self) -> list[Event]:
        ...  # seeded generator, deterministic under self.seed
```

Register it in `kairos/ingestion/sources/__init__.py::build_sources`. Synthetic
mode must never touch the network — CI ingests through it.

## Adding a specialist agent

1. Create `kairos/agents/specialists/<domain>.py` building an agent via
   `specialist_agent(domain=..., title=..., focus=...)`.
2. Export a factory from `kairos/agents/specialists/__init__.py::build_all`.
3. Add the domain to `ACTIONS` and `DOMAIN_KEYWORDS` in `kairos/rl/policy.py`
   so routing features pick it up.

## Adding a backend implementation

Implement the ABC from `kairos/core/interfaces.py`, add a construction branch
in `Registry.from_settings`, and extend `Settings.from_env` if new env vars
are needed. Document any new variables in `.env.example`.

## Pull requests

- Keep PRs focused; one behavior change per PR where practical.
- The CI matrix runs Python 3.10–3.12 plus dashboard/rust/docker jobs —
  green across all of them is required.
- Describe *why*, not just *what*; link issues where relevant.
