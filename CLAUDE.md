# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

KAIROS is an open-source autonomous multi-agent platform that ingests
multi-modal event streams, maintains a causal knowledge graph, and runs
Monte Carlo cascade simulations to flag systemic risks. The agent-facing
conventions for this repo live in **`AGENTS.md`** — read it first; the
sections below only call out the few Claude-Code-specific entry points.

## Read first

- `AGENTS.md` — commands, architecture, gotchas (canonical).
- `docs/architecture.md` — pipeline diagram, core contracts, design
  decisions.
- `docs/CONTRIBUTING.md` — PR conventions, adding sources/specialists/backends.
- `README.md` — quickstart, API surface, configuration.

## Common commands

- `KAIROS_BACKEND=memory pytest -q` — full offline suite (always set the
  backend explicitly; memory is the default but tests/CI require it).
- `ruff check kairos/ tests/` — lint (CI: `E,F,I,UP,B`, 100 cols, py310).
- `KAIROS_BACKEND=memory pytest tests/test_<area>.py -k <name> -q` —
  one test.
- `python scripts/quality.py` — full gauntlet: ruff → unit → CRAP
  (threshold 6 on listed modules) → deps → worker QA. On POSIX use
  `make quality` instead. Run this before considering a change done.
- `uvicorn kairos.api.app:app --reload --port 8000` — API + `/docs`.
- `python scripts/demo.py` / `python scripts/seed_data.py --assess` —
  synthetic end-to-end run.
- `kairos-train-meta --algo bandit --iters 500 --out checkpoints/meta_policy.json`
  — train dispatch policy (also `heuristic | contextual | ppo`).
- `cd dashboard && npm install && npm run dev` — Situation Room UI
  (Vite proxies `/api` → `:8000`).
- `docker compose up --build -d` — full stack (Neo4j, Qdrant, Kafka,
  Redis, Prometheus, Grafana).
- Rust hot path (only if editing `rust_sim/`): from `rust_sim/` run
  `cargo clippy --release -- -D warnings`, `cargo test --release`,
  `maturin develop`.

On native Windows, the `Makefile` needs Git Bash/WSL; prefer direct
`pytest`/`ruff`/`uvicorn` invocations. The `make test` target chains
`lint → unit`.

## Architecture in one paragraph

Sources → `IngestionPipeline` → streaming windows → `UnderstandingLayer`
(modality encoders + LLM extraction) → `GraphStore` (causal edges:
`CAUSES`/`AFFECTS`; structural: `LOCATED_IN`/`MENTIONS`) → vector upsert +
anomaly observe → (if severity ≥ `KAIROS_ALERT_THRESHOLD`) Meta-Agent
RL-routed specialist swarm (`heuristic | bandit | contextual | ppo`) →
`RiskAssessment` → `CascadeSimulator` (Python reference or Rust PyO3
kernel, transparent dispatch) → `AlertEngine` + webhooks + Prometheus →
React/Three.js dashboard. Everything wires through
`Registry.from_settings(Settings.from_env())`; never instantiate backends
directly. See `docs/architecture.md` for the full diagram and contract
table.

## Non-obvious rules (don't get burned)

- `Orchestrator` is a lazy FastAPI singleton — call
  `reset_orchestrator()` between tests, never `Orchestrator()` at import
  time.
- Event dedup is load-bearing: duplicate `event.id` (10k LRU) skips graph
  writes **and** reassessment. Tests assert this.
- `RiskAssessment` is persisted *after* `cascade_effects` are attached;
  reading `assessment:<id>` too early yields a stale blob. The e2e test
  guards it.
- Graph IDs are namespaced: `ent:<lower>`, `reg:<UPPER>`, raw event ids
  for `evt_*`. Only `CAUSES`/`AFFECTS` are causal edges; the others are
  structural with confidence 1.0.
- Cascade tests are **distributional**, not bit-exact — same semantics
  across Python and Rust kernels, different RNG draws. Assert
  theory-derived bounds, not floats.
- `KAIROS_BACKEND=docker` requires running Kafka/Neo4j/Qdrant/Redis and
  the `[all]` extras; CI never uses it.
- `Settings.from_env()` is the only supported config loader — no `.env`
  reading outside Docker.
- All randomness takes a seed from `Settings.seed`. No module-level
  unseeded RNGs.
- All outbound HTTP goes through `kairos.security.safe_fetch.safe_fetch`;
  raw `requests.get`/`post` are caught by `check_deps.py` anti-patterns.
  The webhook dispatcher is the only call site that may opt into
  internal targets via `KAIROS_WEBHOOK_ALLOW_INTERNAL`; the `docker`
  backend refuses that setting.
- `ToolSpec.capability` is enforced for the assessment agent
  (`denied_capabilities = {"memory.write", "agent.spawn"}`). New
  write-capable tools must declare their capability and be added to
  that deny-set if the assessment agent must not see them.

## Tooling note

Project exploration and edits should go through the `lean-ctx` MCP tools
(`ctx_compose`, `ctx_read`, `ctx_search`, `ctx_patch`) — native Grep/Glob
are denied by policy. The local source-edit gate still uses native
`Read` before `Edit`/`Write`. See `AGENTS.md` "Stack & Layout" for
module-by-module pointers and `docs/architecture.md` for contracts.
