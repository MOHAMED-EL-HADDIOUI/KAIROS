<p align="center">
  <img src="assets/logo.svg" width="100%" alt="KAIROS — Knowledge-driven Autonomous Intelligence for Real-time Observational Synthesis" />
</p>

<p align="center">
  <a href="https://github.com/MOHAMED-EL-HADDIOUI/KAIROS"><img src="https://img.shields.io/badge/GitHub-KAIROS-080A12?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://github.com/MOHAMED-EL-HADDIOUI/KAIROS/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/MOHAMED-EL-HADDIOUI/KAIROS/ci.yml?branch=main&label=CI&style=for-the-badge&logo=githubactions&logoColor=white&labelColor=11131C&color=6366F1" alt="CI"/></a>
  <a href="https://github.com/MOHAMED-EL-HADDIOUI/KAIROS/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-6366F1?style=for-the-badge&labelColor=11131C" alt="License"/></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-0EA5E9?style=flat-square&logo=python&logoColor=white&labelColor=11131C" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white&labelColor=11131C" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/React-Three.js-58C4DC?style=flat-square&logo=react&logoColor=white&labelColor=11131C" alt="React"/>
  <img src="https://img.shields.io/badge/Rust-PyO3-DEA584?style=flat-square&logo=rust&logoColor=white&labelColor=11131C" alt="Rust"/>
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white&labelColor=11131C" alt="Docker"/>
  <img src="https://img.shields.io/badge/Neo4j-Qdrant_Kafka_Redis-0EA5E9?style=flat-square&labelColor=11131C" alt="Stack"/>
</p>

<p align="center">
  <b>An open-source autonomous multi-agent platform that ingests planetary-scale, multi-modal event streams, maintains a living causal knowledge graph, and runs Monte Carlo cascade simulations to flag systemic risks before they materialize.</b>
</p>

<p align="center">
  <a href="#-quickstart-zero-infra"><b>Quickstart</b></a> •
  <a href="docs/architecture.md">Architecture</a> •
  <a href="#-dashboard--situation-room">Dashboard</a> •
  <a href="http://localhost:8000/docs">API Docs</a> •
  <a href="#-configuration">Config</a> •
  <a href="docs/CONTRIBUTING.md">Contributing</a>
</p>

---

> **Why KAIROS?** Global crises don't emerge in isolation — they cascade through interconnected systems humans monitor in silos. **KAIROS is a planetary nervous system**: it continuously reads the world, understands cross-domain causality, and runs millions of *what-if* simulations to surface supply-chain collapses, market contagions, and climate cascades **days before** traditional systems.

### ✨ Highlights

|  | Capability | What it means |
|---|---|---|
| 🧠 | **Living causal graph** | Temporal `Event → Entity → Region` graph (`CAUSES`/`AFFECTS`) with confidence & time; traversed by `causal_paths` and cascade engine |
| 🤖 | **RL-routed agent swarm** | 4 specialists (geo / economic / climate / health) orchestrated by a Meta-Agent (heuristic · bandit · contextual · PPO) |
| ⚡ | **Rust hot path** | Monte Carlo kernel in `rust_sim/` (PyO3) — transparent dispatch, Python-parity, distributional tests |
| 🔮 | **Digital Twin** | `remove` / `weaken` any node/edge, re-run the cascade, diff intervention impact |
| 📦 | **Zero-infra mode** | `KAIROS_BACKEND=memory` — entire platform in-process, deterministic `MockLLM`, seeded RNGs. One env var flips to Kafka/Neo4j/Qdrant/Redis |
| 🔌 | **Pluggable LLMs** | `mock` (offline) · `openai` · `anthropic` behind one `LLMClient` protocol |
| 📡 | **Operated by default** | Prometheus metrics · Grafana · webhooks · Docker Compose · K8s manifests · GitHub Actions |

---

## 🗺️ How it flows

```mermaid
flowchart LR
    S[(Sources<br/>USGS · GDELT · RSS · NOAA<br/>Finance · Social)] --> I[Ingestion<br/>pipeline]
    I --> W[Streaming<br/>windows · bursts]
    W --> U[Understanding<br/>LLM extraction<br/>+ embeddings]
    U --> G[(Causal Knowledge Graph<br/>Neo4j / MemoryGraphStore)]
    G --> M{Meta-Agent<br/>RL router}
    M --> A[Specialist Swarm<br/>ReAct loops + tools]
    A --> C[Monte Carlo Cascade<br/>Python / Rust]
    C --> T[Digital Twin<br/>counterfactuals]
    C --> AL[Alerts<br/>webhooks · Prometheus]
    G -.-> C
    AL --> D[React + Three.js<br/>Situation Room]
    U -.-> V[(Vectors<br/>Qdrant / Memory)]
```

Or compact:

```
sources ──▶ ingestion ──▶ streaming ──▶ understanding ──▶ knowledge graph
                                                             │
        alerts ◀── Monte Carlo cascade ◀── meta-agent ◀──────┘
          │            (+ Rust kernel)      (4 specialists + RL router)
          ▼
   webhooks · Prometheus · React 3-D situation room
```

Full deep-dive: [`docs/architecture.md`](docs/architecture.md)

---

## 🚀 Quickstart (zero infra)

> Requires Python 3.10+ · No Docker needed

```bash
pip install -e ".[dev]"
KAIROS_BACKEND=memory pytest -q        # full offline suite
python scripts/demo.py                 # staged synthetic crisis scenario
python scripts/seed_data.py --assess   # push synthetic events through the spine
```

### Serve the API

```bash
uvicorn kairos.api.app:app --reload              # http://localhost:8000/docs
python -m kairos.ingestion.worker --interval 30 --max-passes 5   # ingest daemon
python -m kairos.agents.worker --max-events 20                   # agent daemon
```

### Try it

```bash
curl -s localhost:8000/health | jq

curl -s -X POST localhost:8000/events -H 'content-type: application/json' \
  -d '{"events":[{"source":"usgs","title":"M6.8 quake off Taiwan","geo":{"region":"TW"},"severity":0.9}]}' | jq

curl -s localhost:8000/alerts | jq
curl -s "localhost:8000/graph/stats" | jq
```

### Train the dispatch policy

```bash
kairos-train-meta --algo bandit --iters 500 --out checkpoints/meta_policy.json
# also: --algo heuristic | contextual | ppo
```

<details>
<summary><b>🐳 Full stack (Docker) — Kafka + Neo4j + Qdrant + Redis + Monitoring</b></summary>

```bash
cp .env.example .env   # edit as needed
docker compose up --build -d
# API        http://localhost:8000/docs
# Grafana    http://localhost:3000  (anonymous viewer)
# Prometheus http://localhost:9090
# Neo4j      http://localhost:7474  (neo4j/kairosdev)
# Qdrant     http://localhost:6333
```

```bash
docker compose logs -f api agents ingestion
docker compose ps
docker compose down -v  # stop + wipe volumes
```

K8s manifests live in [`infra/k8s/`](infra/k8s/) · Grafana dashboards in [`infra/grafana/`](infra/grafana/) · Prometheus in [`infra/prometheus/`](infra/prometheus/prometheus.yml)

</details>

---

## 🎮 Dashboard — Situation Room

```bash
cd dashboard && npm install && npm run dev   # http://localhost:5173 → proxies /api to :8000
npm run build                                # production bundle → dashboard/dist
```

- **Three.js globe** — events plotted by `geo` + `severity` (color/scale)
- **Event feed** — live `enriched.events` stream
- **Risk board** — assessments with cascade tables (`probability` · `mean_impact` · `paths`)
- **Alerts** — acknowledge flow (`POST /alerts/{id}/ack`)
- **Agent timeline** — ReAct `thought → tool → result` traces

> Override API target: `VITE_KAIROS_API=http://localhost:8000 npm run dev`

---

## ⚙️ Configuration

All settings are **env-driven** (`KAIROS_` prefix) — see [`.env.example`](.env.example). No `.env` file is loaded outside Docker; `Settings.from_env()` reads `os.environ`.

| Variable | Default | Purpose |
|---|:---:|---|
| `KAIROS_BACKEND` | `memory` | `memory` (in-process) or `docker` (real infra) |
| `KAIROS_LLM` | `mock` | `mock` · `openai` · `anthropic` |
| `KAIROS_MC_RUNS` | `2000` | Monte Carlo runs per cascade |
| `KAIROS_CASCADE_DEPTH` | `4` | Max propagation depth |
| `KAIROS_ALERT_THRESHOLD` | `0.55` | Risk score that fires an alert (`trigger = max(0.5, threshold)`) |
| `KAIROS_VECTOR_DIM` | `128` | Embedding dimension |
| `KAIROS_ENABLE_ST` / `CLIP` / `WHISPER` / `VIDEO` | `0` | Heavy encoders (need `[torch]`) |
| `NEO4J_URI` · `QDRANT_URL` · `KAFKA_BOOTSTRAP` · `REDIS_URL` | — | Docker-mode endpoints |

<details>
<summary><b>API surface</b> (FastAPI — lazy <code>Orchestrator</code> singleton)</summary>

```
GET  /health              → status + graph/vector/alert counts
GET  /metrics             → Prometheus text
POST /events              → enrich → embed → graph → (maybe) assess
GET  /events?limit=50     → recent enriched events
POST /assess              → swarm + cascade + alerts (use_recent or explicit events)
GET  /assessments[/{id}]  → persisted RiskAssessments (key assessment:<id>)
GET  /agents/traces       → ReAct traces
POST /graph/query         → mode: node | neighbors | subgraph | paths
GET  /graph/stats         → node/edge counts
POST /simulate            → Monte Carlo from explicit sources
GET  /alerts              → list (level, unacknowledged_only)
POST /alerts/{id}/ack     → acknowledge
GET/POST/DELETE /webhooks → alert webhooks
```

</details>

---

## 📁 Repository layout

```
kairos/
  core/          events schema, interfaces, registry, LLM clients, memory backends
  ingestion/     source adapters (USGS, GDELT, RSS, NOAA, finance, social) + pipeline
  streaming/     tumbling windows, burst detection, stream processor
  understanding/ multi-modal encoders + LLM extraction facade
  graph/         causal schema, stores (memory/Neo4j), temporal memory, GraphRAG
  prediction/    anomaly detection, forecasting, Monte Carlo cascade, digital twin
  agents/        ReAct runtime, specialist agents, meta-agent, tool libraries
  rl/            dispatch policies, PPO trainer, training environment
  api/           FastAPI app, alert engine, Prometheus metrics
rust_sim/        Rust Monte Carlo kernel (PyO3, maturin)
dashboard/       React + three.js operations console (Vite)
infra/           prometheus, grafana, kubernetes manifests
scripts/         demo.py, seed_data.py
docs/            architecture, contributing, roadmap
assets/          logo.svg, icon.svg
```

---

## 🧪 Development

```bash
ruff check kairos/ tests/                     # lint (CI: E,F,I,UP,B — 100 cols, py310)
KAIROS_BACKEND=memory pytest -q               # test
KAIROS_BACKEND=memory pytest tests/test_api.py -k test_health -q  # single test
make test                                     # lint → test (needs Git Bash/WSL on Windows)

# Rust (only if touching rust_sim/)
cargo clippy --release -- -D warnings   # cwd: rust_sim/
cargo test --release
maturin develop                          # build PyO3 extension
```

CI: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) → matrix `3.10|3.11|3.12` (`ruff` → `pytest`), parallel `dashboard` build + `rust_sim` clippy/test, plus `docker build -t kairos:ci .` on push.

> **Gotchas for agents/humans:** Never instantiate backends directly — use `Registry.from_settings(Settings.from_env())`. `Orchestrator` builds lazily (`get_orchestrator()`); tests call `reset_orchestrator()`. Duplicate `event.id` is deduped (10k LRU, no graph/assess). Assessment blob is re-persisted *after* cascade effects — reading earlier yields stale data. Graph IDs are namespaced: `ent:<lower>`, `reg:<UPPER>`, `CAUSES`/`AFFECTS` only are causal. See [`AGENTS.md`](AGENTS.md).

---

## 🗺️ Roadmap

- **v0.1 (now)** — dual backends, 6 adapters, understanding facade, causal graph + GraphRAG, cascade + twin, swarm + RL, FastAPI + alerts, dashboard, compose/k8s/CI ✅
- **v0.2** — real encoder weights (ST/CLIP/Whisper) · integration tests on live services · hot-reload policy server · per-region webhook routing · worker backpressure / dead-letter
- **v0.3+** — graph induction & Bayesian confidence lifecycle · incremental cascade · GPU batch inference & ONNX · multi-region API · scenario studio in the dashboard

See [`docs/roadmap.md`](docs/roadmap.md) for full plan.

---

## 🤝 Contributing

PRs welcome! See [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) for style, testing, and branching guidance.

---

## 👨‍💻 Author

<p align="center">
  <b>Mohamed El Haddioui</b> — AI Engineer · Multi-Agent Systems · Causal AI
</p>

<p align="center">
  <a href="https://github.com/MOHAMED-EL-HADDIOUI/KAIROS"><img src="https://img.shields.io/badge/GitHub-KAIROS-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://www.linkedin.com/in/mohamed-el-haddioui-ba8ba8170/"><img src="https://img.shields.io/badge/LinkedIn-Mohamed_El_Haddioui-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
  <a href="https://mohamedelhaddioui.netlify.app/"><img src="https://img.shields.io/badge/Portfolio-mohamedelhaddioui.netlify.app-00C7B7?style=for-the-badge&logo=netlify&logoColor=white" alt="Portfolio"/></a>
  <a href="mailto:mohamedelhaddioui99@gmail.com"><img src="https://img.shields.io/badge/Email-mohamedelhaddioui99@gmail.com-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Email"/></a>
</p>

<p align="center">
  <a href="https://github.com/MOHAMED-EL-HADDIOUI/KAIROS">github.com/MOHAMED-EL-HADDIOUI/KAIROS</a> •
  <a href="https://www.linkedin.com/in/mohamed-el-haddioui-ba8ba8170/">linkedin.com/in/mohamed-el-haddioui</a> •
  <a href="mailto:mohamedelhaddioui99@gmail.com">mohamedelhaddioui99@gmail.com</a> •
  <a href="https://mohamedelhaddioui.netlify.app/">mohamedelhaddioui.netlify.app</a>
</p>

<p align="center">
  <i>Built with passion for planetary-scale intelligence — if KAIROS helped you, please ⭐ the repo!</i>
</p>

---

## 📄 License

**Apache-2.0** — see [LICENSE](LICENSE) (or `pyproject.toml`). Commercial use, modification, and distribution allowed.

<p align="center">
  <sub>© 2026 Mohamed El Haddioui · KAIROS — Knowledge-driven Autonomous Intelligence for Real-time Observational Synthesis</sub>
</p>
