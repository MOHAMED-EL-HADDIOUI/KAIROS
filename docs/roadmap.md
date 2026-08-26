# Roadmap

Where KAIROS is headed. Anything not listed here is fair game to propose —
open an issue with a problem statement before large builds.

## Now (v0.1 — current)

- [x] Dual-mode backends (memory / docker) behind core interfaces
- [x] Six ingestion adapters + streaming windows/burst detection
- [x] Multi-modal understanding facade with pluggable LLMs
- [x] Causal knowledge graph (memory + Neo4j), temporal memory, GraphRAG retrieval
- [x] Monte Carlo cascade engine with optional Rust kernel
- [x] Digital-twin counterfactuals (remove/weaken)
- [x] Specialist swarm + RL dispatch policies (heuristic/bandit/contextual/PPO)
- [x] FastAPI surface, alert engine with webhooks, Prometheus metrics
- [x] React + three.js operations console
- [x] Compose stack, Kubernetes manifests, CI, demo/seed scripts

## Next (v0.2 — hardening)

- [ ] Real model weights behind feature flags (ST embeddings, CLIP, Whisper,
      PatchTST) with a weights cache and graceful CPU fallbacks
- [ ] Neo4j/Qdrant/Kafka adapters exercised by an opt-in integration test job
      against docker-compose services
- [ ] Policy server: hot-reload trained dispatch policies from checkpoints,
      A/B two policies via metrics
- [ ] Alert routing rules (per-region/per-domain webhook filters) and
      deduplication windows
- [ ] Backpressure + retry semantics for the workers; dead-letter topics

## Later (v0.3+ — scale & smarts)

- [ ] Graph induction from historical co-occurrence: learn CAUSES candidates
      and promote them through a confidence lifecycle (candidate → validated)
- [ ] Bayesian confidence updating as corroborating/contradicting events land
- [ ] Streaming cascade re-simulation (incremental updates on graph deltas)
- [ ] GPU batch inference for encoders; ONNX export for the small nets
- [ ] Multi-region deployment story for the API tier (read replicas of the
      graph, regional ingestion workers)
- [ ] Scenario studio in the dashboard: draw interventions on the globe,
      run the twin, diff cascades visually

## Open problems we want help with

- Calibrating risk scores against realized outcomes (proper scoring rules)
- Entity resolution across noisy multi-lingual sources without heavy models
- Explainability: turning a cascade simulation into a human-readable causal
  narrative with evidence links back to source events
