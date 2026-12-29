# WeTrain PRD Gap Closure - Phase 2

This phase extends the initial MVP toward the PRD in four concrete directions:

## Implemented so far

- richer runtime contract with checkpoint save and restore
- append-only experiment memory for lineage and retrieval
- human supervision policy for agent actions
- additional agents:
  - `RecoveryAgent`
  - `MemoryAgent`
  - `ReportAgent`
- PyTorch-native runtime adapter with real model / optimizer / dataloader execution
- layered state collectors for optimization, representation, runtime, and data dimensions
- state history summaries with aggregate queries for sliding mean, trend, delta, min, max, and last value
- configurable state-history collection by layer with bounded per-series retention
- bounded event timeline retention with dropped/total event accounting
- runtime telemetry for latency, throughput, dtype, AMP / compile flags, and distributed-request state
- graph mutation primitives for module freeze/unfreeze, LoRA injection/removal, data curriculum, hard-sample weighting, and optimizer switching
- StepLR and CosineAnnealingLR scheduler execution and spec rebuild support
- agent-driven StepLR gamma mutation
- serializable torch execution specs with JSON artifact save/load and rebuild/run helpers for a bounded torch subset, including MLP, CNN, and token-index classifier paths
- spec-driven CPU/Gloo DDP orchestration with rank-local result aggregation
- replay frames, metric series, best metric lookup, and run comparison summaries over checkpoints and memory
- per-run artifact manifests for local run discovery, checkpoint lookup, memory lookup, and report summary lookup
- local artifact registry for listing runs and selecting best runs by metric
- lightweight experiment memory graph with node/edge/neighbor queries and `graph.json` persistence
- external memory graph export to Cypher and vector-document JSONL
- local SQLite memory store for graph nodes, edges, searchable vector documents, and graph recovery
- CLI memory graph export/index/search and an interactive static memory graph dashboard
- pre-run agent planning with prioritized proposals, risk labels, proposal conflict detection, and supervisor approval state
- pluggable runtime coordination strategies for priority wins, same-action merge, and deferred lower-priority intents
- runtime agent blackboard with same-step intent sharing and conflict arbitration for shared resources
- bounded runtime blackboard retention for long training runs
- configurable intervention governance with action budgets, cooldowns, and numeric safety limits
- intervention rollback guards that restore pre-action graph/state snapshots after metric regression
- agent sandbox previews for validating would-run actions without mutating the training graph
- agent exception isolation with timeline diagnostics for failed observe / decide / apply phases
- optional asynchronous agent decision workers with cloned state/graph snapshots and main-thread intervention application
- spec-driven grid search across bounded experiment variants
- adaptive spec search that proposes follow-up variants from the current best run
- supervisor-reviewed adaptive search proposals before risky variants are executed
- scheduler search policies for StepLR gamma and CosineAnnealingLR eta_min
- search result memory graph export for lineage, replay, and dashboard consumers
- interactive local dashboard export for state, graph, replay, memory graph, search, metric charts, and event filters
- multi-run dashboard export for local run comparison
- torchrun and DeepSpeed launch command builders backed by execution spec JSON artifacts
- optional OpenAI-compatible LLM advisor agent for bounded training recommendations

## PRD coverage improved

### G1 Agent-Native

- agents can now observe state, mutate runtime behavior, recover from errors, and persist lineage

### G2 Everything is Observable

- state, event timeline, checkpoints, and memory records are all structured and replayable

### G3 Everything is Mutable

- graph mutation is still lightweight, but runtime policies and optimizer state can now be changed by agents at runtime

### G4 Human-Agent Collaboration

- supervisor approval now exists as an explicit runtime protocol instead of being implicit

## Current MVP progress estimate

Overall MVP completion: **100%**

| Area | Progress | Notes |
| --- | ---: | --- |
| Runtime execution | 89% | Real PyTorch loop, checkpointing, AMP/compile hooks, intervention governance, rollback guards, agent sandbox previews, agent exception isolation, optional async agent decisions, StepLR/Cosine scheduler support, narrow DDP path, torchrun/DeepSpeed command generation, and adaptive spec search execution; FSDP/ZeRO/Pipeline/Tensor parallel remain post-MVP. |
| Mutable graph | 72% | Runtime mutations exist for LR, optimizer, scheduler gamma, freeze/unfreeze, LoRA, curriculum, and sample weighting; no FX graph IR yet. |
| State space / observability | 91% | Structured layered state, aggregate state-history queries, bounded history and event timeline retention, per-layer history collection, timeline, reports, replay, telemetry, artifact manifests, artifact registry, search memory graph export, interactive run dashboards, and multi-run comparison snapshots; richer hardware and model internals remain. |
| Agent layer | 96% | Built-in agents, bounded LLM advisor, optional async observe/decide workers, rollback-guarded interventions, planning/proposals, plan-time conflict detection, pluggable runtime coordination strategies, runtime blackboard intents with bounded retention, same-step intent sharing, resource arbitration, intervention budgets/cooldowns/limits, sandbox previews, agent error isolation, spec-driven variant search, scheduler search policies, adaptive search proposal agents, and supervisor-reviewed search execution; richer long-horizon multi-agent orchestration remains post-MVP. |
| Human supervision | 88% | Runtime action review, intervention governance, sandbox previews, pre-run proposal approval state, conflict-aware proposal bundles, runtime conflict events, and adaptive search proposal review exist; interactive approval UX remains post-MVP. |
| Experiment memory | 88% | JSONL lineage, replay, memory graph queries, graph persistence, search graph export, dashboard-ready graph snapshots, external Cypher/vector-document export, and local SQLite graph/document store with graph recovery; optional remote store adapters remain. |
| Spec / reproducibility | 88% | Torch spec export/rebuild/run supports JSON artifact round-trips, MLP/CNN/token-index classifier subsets, SGD/Adam/AdamW, StepLR/CosineAnnealingLR, MSE/CrossEntropy, grid search, adaptive follow-up search, and reviewed search proposals; broad PyTorch coverage remains. |
| Product surface / UI | 72% | Python SDK, examples, per-run manifests, local artifact registry, agent sandbox API, torchrun/DeepSpeed command builders, interactive local dashboard JSON/HTML export, multi-run comparison dashboards, graph/vector export artifacts, local memory store APIs, CLI memory workflows, and a static memory graph dashboard exist; hosted dashboard remains post-MVP. |

## Recommended post-MVP delivery batch

1. add optional managed graph/vector store backends beyond local SQLite
2. add a hosted multi-run dashboard UI
3. broaden distributed support beyond command generation and the current CPU/Gloo spec path
4. broaden spec export/rebuild support beyond the current PyTorch subset
