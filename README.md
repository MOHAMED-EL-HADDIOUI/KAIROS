# KAIROS

**Knowledge-driven Autonomous Intelligence for Real-time Observational Synthesis**

An open-source autonomous multi-agent platform that ingests planetary-scale,
multi-modal event streams, maintains a living **causal knowledge graph**,
orchestrates a swarm of specialist AI agents routed by an RL-trained
meta-agent, and runs **Monte Carlo cascade simulations** to flag systemic
risks — supply-chain collapses, market contagions, climate cascades — before
they materialize.

```
sources ──▶ ingestion ──▶ streaming ──▶ understanding ──▶ knowledge graph
                                                             │
        alerts ◀── Monte Carlo cascade ◀── meta-agent ◀──────┘
          │            (+ Rust kernel)      (4 specialists + RL router)
          ▼
   webhooks · Prometheus · React 3-D situation room
```

## Highlights

- **Zero-infrastructure mode** — the entire platform runs in-process on
  deterministic in-memory backends (`KAIROS_BACKEND=memory`). No Docker needed
  to develop or test.
- **Dual-mode backends** — every dependency (Kafka broker, Neo4j graph,
  Qdrant vectors, Redis KV) sits behind an interface; flip one env var and the
  same code runs against real infrastructure.
- **Pluggable LLMs** — `MockLLM` (deterministic, offline), OpenAI and
  Anthropic clients behind one protocol.
- **Rust hot path** — the Monte Carlo cascade kernel ships as a PyO3 extension
  (`kairos_rust_sim`) with exact Python-parity semantics; it is picked up
  automatically when installed.
- **RL-routed agent swarm** — heuristic / bandit / contextual / PPO policies
  decide which specialists see which events; policies persist as JSON.
- **Counterfactual digital twin** — remove a node or weaken a causal edge and
  re-run the cascade to quantify intervention impact.
- **Operated out of the box** — Prometheus metrics, Grafana dashboard, webhook
  alerting, Docker Compose stack, Kubernetes manifests, GitHub Actions CI.

## Quickstart (offline, zero infrastructure)

```bash
pip install -e ".[dev]"
pytest                     # full test-suite, memory mode
python scripts/demo.py     # staged end-to-end synthetic crisis scenario
python scripts/seed_data.py --assess   # push synthetic events through the spine
```

Serve the API and explore it:

```bash
uvicorn kairos.api.app:app --reload     # http://localhost:8000/docs
python -m kairos.ingestion.worker --interval 30 --max-passes 5   # ingest daemon
python -m kairos.agents.worker --max-events 20                   # agent daemon
```

Try it:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/events -H 'content-type: application/json' \
  -d '{"events":[{"source":"usgs","title":"M6.8 quake off Taiwan",
       "geo":{"region":"TW"},"severity":0.9}]}'
curl -s localhost:8000/alerts
```

Train the dispatch policy:

```bash
kairos-train-meta --algo bandit --iters 500 --out checkpoints/meta_policy.json
```

## Full stack (Docker)

```bash
cp .env.example .env      # then edit as needed
docker compose up --build
# API       http://localhost:8000/docs
# Grafana   http://localhost:3000   (anonymous viewer)
# Prometheus http://localhost:9090
```

Compose starts Kafka (KRaft), Neo4j, Qdrant, Redis, MinIO, the API, both
workers, and the monitoring stack. Kubernetes manifests (Deployment, Service,
HPA, ConfigMap) live in `infra/k8s/`.

## Configuration

All settings are environment-driven (prefix `KAIROS_`); see `.env.example`
for the full list. The essentials:

| Variable | Default | Purpose |
|---|---|---|
| `KAIROS_BACKEND` | `memory` | `memory` or `docker` backends |
| `KAIROS_LLM` | `mock` | `mock` \| `openai` \| `anthropic` |
| `KAIROS_MC_RUNS` | `2000` | Monte Carlo runs per cascade |
| `KAIROS_CASCADE_DEPTH` | `4` | max propagation depth |
| `KAIROS_ALERT_THRESHOLD` | `0.55` | risk score that fires an alert |
| `NEO4J_URI` / `QDRANT_URL` / `KAFKA_BOOTSTRAP` | — | docker-mode endpoints |

## Dashboard

```bash
cd dashboard && npm install && npm run dev   # vite dev server, proxies /api
```

A three.js globe plots live events by severity; panels stream the event feed,
risk assessments with cascade tables, alerts (with acknowledge), and agent
traces.

## Repository layout

```
kairos/
  core/         events schema, interfaces, registry, LLM clients, memory backends
  ingestion/    source adapters (USGS, GDELT, RSS, NOAA, finance, social) + pipeline
  streaming/    tumbling windows, burst detection, stream processor
  understanding/ multi-modal encoders + LLM extraction facade
  graph/        causal schema, stores (memory/Neo4j), temporal memory, GraphRAG
  prediction/   anomaly detection, forecasting, Monte Carlo cascade, digital twin
  agents/       ReAct runtime, specialist agents, meta-agent, tool libraries
  rl/           dispatch policies, PPO trainer, training environment
  api/          FastAPI app, alert engine, Prometheus metrics
rust_sim/       Rust Monte Carlo kernel (PyO3, maturin)
dashboard/      React + three.js operations console
infra/          prometheus, grafana, kubernetes manifests
scripts/        demo.py, seed_data.py
docs/           architecture, contributing, roadmap
```

## Documentation

- [Architecture deep-dive](docs/architecture.md)
- [Contributing guide](docs/CONTRIBUTING.md)
- [Roadmap](docs/roadmap.md)

## License

Apache-2.0

