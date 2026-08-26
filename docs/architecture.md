# Architecture

KAIROS is a pipeline of stages connected by an in-process (or Kafka) event
broker. Every stage is defined by an abstract interface in
`kairos/core/interfaces.py`, with a deterministic in-memory implementation for
offline work and production adapters for Docker deployments.

```
┌────────────┐   raw.* topics    ┌───────────┐  processed topic ┌──────────────┐
│  Sources   │──────────────────▶│ Streaming │─────────────────▶│ Orchestrator │
│ usgs gdelt │                   │ windows,  │                  │  process()   │
│ rss noaa…  │                   │ bursts,   │                  └──────┬───────┘
└────────────┘                   │ dedup     │                         │
                                 └───────────┘          ┌──────────────▼──────────────┐
                                                        │ UnderstandingLayer          │
                                                        │ modality → encoder + LLM    │
                                                        └──────────────┬──────────────┘
                                                                       │ Extraction
                                              ┌────────────────────────▼─────────────┐
                                              │ Knowledge graph                      │
                                              │ nodes: Event/Entity/Region           │
                                              │ edges: CAUSES/AFFECTS/LOCATED_IN/…   │
                                              │ stores: MemoryGraphStore | Neo4j     │
                                              └────────────────────────┬─────────────┘
                                                                       │
                                     ┌─────────────────────────────────▼──────────┐
                                     │ Meta-agent                                 │
                                     │ policy (heuristic/bandit/contextual/PPO)   │
                                     │   → k specialists run ReAct tool loops     │
                                     │   → hypotheses merged → RiskAssessment     │
                                     └───────┬────────────────────────────┬───────┘
                                             │                            │
                              ┌──────────────▼──────────┐    ┌────────────▼───────────┐
                              │ CascadeSimulator        │    │ AlertEngine            │
                              │ Monte Carlo over graph  │    │ threshold → Alert      │
                              │ python | rust kernel    │    │ webhooks + Prometheus  │
                              └─────────────────────────┘    └────────────────────────┘
```

## Core contracts (`kairos/core/interfaces.py`)

| Interface | Methods | Memory impl | Production impl |
|---|---|---|---|
| `Broker` | publish / subscribe / history / topics | `InMemoryBroker` | Kafka |
| `VectorStore` | upsert / search / count | `InMemoryVectorStore` | Qdrant |
| `GraphStore` | add_node/add_edge/get/neighbors/subgraph/causal_paths/stats | `MemoryGraphStore` | Neo4j |
| `KVStore` (memory) | get/set/append/keys | `InMemoryKV` | Redis |
| `LLMClient` | complete(system, prompt, json_mode) | `MockLLM` | OpenAI / Anthropic |

`Registry.from_settings(settings)` wires one coherent set and returns it as a
single object; the orchestrator and both workers build everything from it.

## Data model

- **Event** — pydantic model: source enum, title/text, geo point, entities,
  severity ∈ [0,1], embedding; derives `topic_key()` (e.g. `usgs:taitung…`)
  and `region_key()`.
- **Extraction** — entities, typed causal relations, keywords, sentiment,
  summary.
- **Knowledge graph schema** (`kairos/graph/schema.py`) — node ids are
  namespaced and lower-cased: `evt_*`, `ent:<name>`, `reg:<ISO region>`;
  edge kinds include CAUSES, AFFECTS, LOCATED_IN, MENTIONS (non-causal);
  every edge carries a confidence and a temporal log.
- **RiskAssessment** — scenario, risk score, specialist hypotheses,
  simulated `cascade_effects`, recommended actions. Persisted to KV under
  `assessment:<id>` **after** cascade simulation attaches effects.
- **Alert** — level derived from risk score (≥0.8 critical, ≥0.65 warning,
  ≥0.45 watch), persisted under `alert:<id>` and appended to `alerts`.

## The cascade engine

`CascadeSimulator.simulate(sources, severity)` runs N independent propagations
over the causal graph: each edge fires with probability = confidence, impact
decays by `decay^depth`, propagation stops when transmitted impact falls below
`threshold`. It aggregates hit probability, mean/max impact, and first-reach
depth per node. The Python reference and the Rust kernel (`rust_sim/src/lib.rs`)
are semantically identical (same RNG consumption order, same cutoffs); tests
assert distributional properties only so either backend passes.

`DigitalTwin.compare(remove=… | weaken=(src,dst), factor)` copies the store,
applies the intervention, re-runs the rollout, and returns baseline vs.
intervention with per-node probability deltas.

## RL dispatch

`context_features(events)` encodes domain keyword affinities + global signals.
Policies implement `choose(features, k)` / `update(...)`:

- `HeuristicPolicy` — deterministic keyword routing (great default).
- `BanditPolicy` — ε-greedy arm values.
- `ContextualPolicy` — linear softmax over features.
- `PPOPolicy` — clipped-surrogate policy gradient trained against
  `DispatchEnv` (synthetic episodes with known true domains); trains via
  `train_ppo` or the `kairos-train-meta` CLI.

## API surface (`kairos/api/app.py`)

`GET /health`, `GET /metrics` (Prometheus text), `POST/GET /events`,
`POST /assess`, `GET /assessments[/{id}]`, `GET /agents/traces`,
`POST /graph/query` (node/neighbors/subgraph/paths), `GET /graph/stats`,
`POST /simulate`, `GET /alerts`, `POST /alerts/{id}/ack`,
`GET/POST/DELETE /webhooks`.

The FastAPI app builds its `Orchestrator` lazily on first request, so imports
stay cheap and tests can reset state between cases.

## Design decisions

1. **Interfaces first.** Every external system hides behind a small ABC;
   memory implementations make the whole platform testable offline and keep
   CI free of services.
2. **Determinism where it matters.** Seeded RNGs everywhere (sources, models,
   simulations) so failures reproduce; `MockLLM` gives protocol-faithful
   responses without network access.
3. **Rust only at the hot path.** The Monte Carlo inner loop is the only code
   worth rewriting; everything else stays Python for velocity.
4. **Distributional tests.** Simulation tests assert probabilities within
   theory-derived bands rather than exact floats, keeping them valid across
   backends, platforms, and thread counts.
5. **One orchestrator loop.** Dedup → enrich → embed → graph write → anomaly
   observe → (maybe) assess → alert lives in a single method, making the data
   flow auditable end-to-end.
