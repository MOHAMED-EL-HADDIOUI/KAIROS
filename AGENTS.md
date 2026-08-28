# AGENTS.md — KAIROS

## Stack & Layout

- **Python 3.10+** (`pyproject.toml`, hatchling) — package `kairos/`, extras `[all]` (kafka/neo4j/vector/cache) + `[torch]` + `[dev]` (pytest/ruff/httpx/uvicorn). CLI entry: `kairos-train-meta`.
- **Rust** (`rust_sim/`, PyO3 abi3-py310) — Monte Carlo `kairos_rust_sim` extension, built via `maturin`. Pure-Python fallback is reference.
- **React + Vite + three.js** (`dashboard/`) — proxies `/api` → `http://localhost:8000` (strip prefix).
- `kairos/core/` interfaces+registry+LLM+memory backends; `ingestion/` adapters+pipeline; `streaming/` windows/bursts; `understanding/` facade; `graph/` schema+stores (memory/neo4j)+GraphRAG; `prediction/` anomaly/forecast/cascade/digital_twin; `agents/` ReAct+specialists+meta; `rl/` dispatch policies; `api/` FastAPI+alerts+metrics; `scripts/demo.py`, `scripts/seed_data.py`; `infra/k8s/`, `infra/prometheus/`, `infra/grafana/`.

## Commands (verify before deviating)

```bash
pip install -e ".[dev]"              # offline work/tests (CI path); full: pip install -e ".[all,dev]"
KAIROS_BACKEND=memory pytest -q      # full offline suite — must set backend (make unit)
ruff check kairos/ tests/            # lint (CI: E,F,I,UP,B  line-length 100  target py310)
make test                            # lint -> unit (requires POSIX make / Git Bash / WSL on Windows)
pytest tests/test_api.py -k test_health -q        # single test (always with KAIROS_BACKEND=memory)
pytest tests/test_e2e.py::test_quake_flows_through_entire_pipeline -q

# Code-quality gauntlet (CI: keep CRAP <= 6 on listed modules, no dep violations)
python scripts/quality.py            # Windows-friendly: ruff -> unit -> CRAP -> deps -> qa-worker
make quality                         # POSIX equivalent (Git Bash / WSL / Linux)
python scripts/qa_worker.py          # agent-worker QA harness alone
```

# Rust (only if touching rust_sim/)
cargo clippy --release -- -D warnings   # cwd rust_sim/
cargo test --release
# build extension: maturin develop  (or pip install -e ./rust_sim — pyproject uses maturin)

# API + workers (memory mode, no Docker)
uvicorn kairos.api.app:app --reload --port 8000   # http://localhost:8000/docs
python -m kairos.ingestion.worker --interval 30 --max-passes 5   # --live for real HTTP sources
python -m kairos.agents.worker --max-events 20 --timeout 2.0

# Demo / seed
python scripts/demo.py
python scripts/seed_data.py --assess
kairos-train-meta --algo bandit --iters 500 --out checkpoints/meta_policy.json

# Dashboard
cd dashboard && npm install && npm run dev    # :5173 proxies /api; build: npm run build
# override API target: VITE_KAIROS_API=http://localhost:8000 npm run dev

# Full stack (needs Docker)
cp .env.example .env && docker compose up --build -d   # api :8000, grafana :3000, prometheus :9090
docker compose config --quiet   # validates compose file (CI docker job)
docker compose logs -f api agents ingestion
```

CI (` .github/workflows/ci.yml`): matrix py 3.10/3.11/3.12 → `pip install -e ".[dev]"` → `ruff check` → `KAIROS_BACKEND=memory pytest`; parallel `dashboard` (npm ci/build) and `rust_sim` (clippy/test) jobs; on push, `docker build -t kairos:ci .`.

## Architecture — What's Non-Obvious

- **Dual-backend via `Registry.from_settings(Settings.from_env())`** (`kairos/core/registry.py:34`, `kairos/config.py:94`): `KAIROS_BACKEND=memory` (default) → `InMemoryBroker/VectorStore/GraphStore/KV`; `docker` → `KafkaBroker/Qdrant/RedisKV/Neo4jGraphStore` (requires `[all]` extras). Tests and `conftest.py:17-28` force `memory` and call `override_settings`. Never instantiate backends directly — go through `Registry`.
- **Orchestrator is the spine** (`kairos/orchestrator.py:70`): `process()` does `understanding.process → ingest_extraction (graph) → vector upsert → anomaly.observe → (if severity≥trigger) meta.assess → cascade simulate → alert evaluate`. `trigger_severity = max(0.5, KAIROS_ALERT_THRESHOLD)` (`kairos/orchestrator.py:98`). `process_batch` is thin loop. `cycle(synthetic=True)` is the pull-mode loop over `IngestionPipeline`.
- **Deduplication is load-bearing** (`kairos/orchestrator.py:123-126`): `_seen: OrderedDict` capped at 10k; duplicate `event.id` → no graph writes, no reassessment, `triggered_assessment=False`. Tests assert this (`tests/test_e2e.py:50`).
- **Assessment persistence quirk**: `Orchestrator.assess` persists `RiskAssessment` to `memory key assessment:<id>` via `MetaAgent`, then re-persists after `cascade_effects` are attached (`kairos/orchestrator.py:206-210`). Reading `assessment:<id>` before that yields stale blob without effects — e2e test guards it.
- **Causal graph schema** (`kairos/graph/schema.py`): IDs are namespaced + normalized: `entity_id` → `ent:<lower>`, `region_id` → `reg:<UPPER>`, `event_node_id` = raw event id. Edge kinds `CAUSES/AFFECTS` are the only `CAUSAL_EDGE_KINDS` traversed by `causal_paths` and `CascadeSimulator`; `LOCATED_IN/MENTIONS` are structural (confidence 1.0). Confidence clamped to [0,1].
- **Cascade engine** (`kairos/prediction/cascade.py:38`): transparent Rust dispatch — if `kairos_rust_sim.run_cascade` imports, it handles all runs; otherwise Python `np.random.default_rng(seed)` loop. Same `seed/decay(0.65)/threshold(0.05)/max_depth` semantics; tests are distributional, not bit-exact. `DigitalTwin.compare(remove|weaken)` copies store then re-runs.
- **FastAPI lazy singleton** (`kairos/api/app.py:34`): `get_orchestrator()` builds on first request; `reset_orchestrator()` tears down registry (tests call it in lifespan). Don't construct `Orchestrator()` at import time. Metrics at `GET /metrics` are Prometheus text.
- **Config is env-only 12-factor** (`kairos/config.py:50`, `.env.example`): prefix `KAIROS_` except `OPENAI_API_KEY / ANTHROPIC_API_KEY / NEO4J_*/QDRANT_*/REDIS_*/KAFKA_*`. No `.env` loading without Docker; `Settings.from_env()` reads `os.environ` with defaults (`KAIROS_BACKEND=memory`, `KAIROS_LLM=mock`, `KAIROS_MC_RUNS=2000`, `KAIROS_CASCADE_DEPTH=4`, `KAIROS_ALERT_THRESHOLD=0.55`).
- **LLM/encoder flags**: `KAIROS_LLM=mock|openai|anthropic`; heavy encoders gated by `KAIROS_ENABLE_ST/CLIP/WHISPER/VIDEO=0` (need `[torch]`).

## Conventions & Gotchas

- **Ruff before pytest**: `make test` enforces `lint -> unit`. CI fails fast on ruff; fix with `ruff check --fix` only where safe.
- **Always set `KAIROS_BACKEND=memory`** for local pytest/scripts unless explicitly testing Docker; omitting it still defaults to memory but be explicit — docker mode needs running Kafka/Neo4j/Qdrant/Redis and optional deps.
- **Windows**: `Makefile` needs Git Bash/WSL. Prefer direct `pytest`/`ruff`/`uvicorn` invocations over `make` on native Windows.
- **Graph/networkx** is a direct dep; docker extras (`kafka-python-ng`, `neo4j`, `qdrant-client`, `redis`) are optional — import errors in `kairos/core/docker_backends.py` only surface in `docker` mode.
- **Broker topics**: raw `raw.*` (GDELT/USGS/etc) vs enriched `enriched.events` and `risk.assessments` (`kairos/orchestrator.py:40`). `recent_events()` reads `ENRICHED_TOPIC` history.
- **Docker compose**: `api`/`ingestion`/`agents` share one image built from `Dockerfile` (python:3.12-slim, `pip install ".[all]"`); workers override `command`; healthchecks gate startup. Neo4j password in compose is `kairosdev`, not `kairos` (default env). Keep `KAIROS_BACKEND=docker` for all compose services.
- **Dashboard proxy** (`dashboard/vite.config.js:8`): rewrite `/api/*` → `/*` on FastAPI; fetch `/api/events` in dev, not `/events` absolute.
- **No pre-commit / no opencode.json** — don't add config that references `instructions` files unless introducing one. Keep docs in `docs/architecture.md` (source of truth for pipeline diagram).

## Security model

KAIROS runs as a long-lived HTTP service that ingests untrusted input (events,
webhook URLs, agent-emitted text). The security boundary is enforced by
four cooperating layers — keep them in mind when adding new outbound HTTP,
new agent-callable tools, or new mutating endpoints.

### Layers

1. **API key** (`kairos/security/api_key.py`) — every non-system route
   requires `X-API-Key: <KAIROS_API_KEY>`. In `docker` backend mode,
   `Settings.from_env()` refuses to start with an empty key. In `memory`
   mode the key is also required unless `KAIROS_AUTH_DISABLED=true` is
   explicitly set (intended for local dev only). Comparison is constant
   time (`hmac.compare_digest`). Open paths: `/health`, `/metrics`.
2. **Security headers** (`kairos/security/middleware.py`) — applied to
   every response: `X-Content-Type-Options: nosniff`, `Referrer-Policy:
   no-referrer`, `X-Frame-Options: DENY`, strict
   `Content-Security-Policy: default-src 'self'`. `Strict-Transport-
   Security` is opt-in via `KAIROS_HSTS=true`. CORS is opt-in via
   `KAIROS_CORS_ALLOWED_ORIGINS` (a non-empty list); `*` is rejected.
3. **Per-IP rate limiter** (`kairos/security/middleware.py:RateLimiter`) —
   three sliding-window buckets: read (60/min), write (10/min), and
   `/simulate` (2/min). The write bucket covers
   `/events /assess /assessments /webhooks /graph /alerts /agents`.
   Tunable via `KAIROS_RATE_LIMIT_PER_MIN`, `…_WRITE_PER_MIN`,
   `…_SIMULATE_PER_MIN`. 429s are metric'd at `kairos_rate_limited_total`.
4. **SSRF guard** (`kairos/security/safe_fetch.py`) — every outbound HTTP
   fetch goes through `safe_fetch(url, method=…)`, which rejects
   non-http(s) schemes, blocks RFC1918/loopback/link-local/cloud-metadata
   ranges (incl. `169.254.169.254`, `127/8`, `::1`, `fc00::/7`,
   `fe80::/10`), and re-validates redirect targets with `allow_redirects
   =False` by default. The webhook dispatcher is the only call site
   that opts into internal targets via `KAIROS_WEBHOOK_ALLOW_INTERNAL`
   (off by default; refused by the `docker` backend).

### Agent surface

- All `ToolSpec` declarations carry a `capability` (e.g. `memory.write`,
  `agent.spawn`, `graph.read`). The assessment agent runs with
  `denied_capabilities = {"memory.write", "agent.spawn"}`, so an
  extraction-LLM prompt injection cannot register webhooks, write to
  shared memory, or spawn subagents.
- `memory_write_tool` validates keys against
  `^[A-Za-z0-9_.:-]{1,128}$` plus a non-empty suffix after the
  `notes:|hypothesis:|finding:` prefix. Glob chars (`*`, `?`) and NUL
  are stripped. Unknown tool names in the ReAct loop are recorded as
  failed steps (not hard exceptions) and abort the run after two
  invalid steps.
- Entity/relation names from LLM extraction are clamped to 200 chars
  and sanitized to `[A-Za-z0-9 _.\-:/]` in `kairos/understanding/text.py`.

### Observability

- `kairos/security/log_scrub.py:ScrubbingFilter` is installed on the
  root logger at app startup. It rewrites `Authorization`, `X-API-Key`,
  `api_key`, `password`, `secret`, `token` values and the query string
  of any URL in a log record, replacing them with `[REDACTED]`.
- All uncaught exceptions in request handlers are converted to
  `{"error": "internal_error", "request_id": "..."}` with status 500;
  the original exception text is logged with the request_id, never
  sent to the client.

### Outbound HTTP — single chokepoint

`safe_fetch` is the only function in the codebase that may issue a
network request. New sources, new tools, or new agent features that
need to fetch a URL must go through it; raw `requests.get`/`post` calls
are rejected by `check_deps.py` (anti-pattern rules).

### Adding a new endpoint

1. Pick the right auth/rate-limit bucket: GETs on the read bucket, any
   POST/DELETE under the write prefixes, `/simulate` on its own bucket.
2. Validate the body via Pydantic models (FastAPI does this for free).
3. If the endpoint accepts a URL (webhook, source feed, agent tool
   arg), call `is_safe_url(url)` and reject with 422 on failure.
4. Add at least one test in `tests/test_security.py` and update
   `docs/security-audit.md` if the endpoint closes a new attack class.

