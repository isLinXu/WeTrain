# WeTrain reference

Read this when you need architecture detail beyond SKILL.md.

## Positioning

WeTrain = training **control plane**:

- Goal-driven (`Goal`)
- Observable (`TrainingState`, timeline events)
- Agent-supervised (`observe → decide → apply`)
- Governed interventions (`InterventionPolicy`, budgets, rollback)
- Experiment memory (JSONL / MemoryGraph / SQLite)

It does **not** replace PyTorch / HF Trainer / YOLO / Unsloth / MS-Swift as the execution engine.

## Runtime stack

```text
Experiment / TorchExperiment / GenericTrainingBridge
  → state, graph, memory, checkpoints, artifacts
    → AgentOrchestrator
      → RuntimeBlackboard + coordination
        → MutationHandler / MutationProvider
          → backend / graph / state mutations
```

## Core types (mental model)

| Type | Role |
|------|------|
| `Experiment` | Fluent builder for goals, agents, artifacts, interventions |
| `TorchExperiment` | WeTrain-owned PyTorch loop |
| `GenericTrainingBridge` | Framework-owned loop observe API |
| `ForeignTrainerAdapter` | Bridge + safe LR write-back helper |
| `Graph` | Mutable runtime graph nodes |
| `TrainingState` | Layered metrics / optimization / runtime / diagnostics |
| `Agent` | observe / decide / apply |
| `StageMachineAgent` / `PolicyPhase` | Multi-phase LR FSM on top of `StatefulAgent` |
| `InterventionPolicy` | Budgets, cooldowns, numeric bounds |
| `SharedAgentBus` / `AgentSnapshot` | Decide-time read-only inter-agent snapshots |
| `SharedTopic` / typed payloads | Versioned topics: stage_machine, agent_lifecycle, governance, halt_intent |
| `read_stage_machine` / `read_governance` / `read_halt_intent` | Resolve typed shared payloads |
| `StorageConfig` / `normalize_backend_type` | Pluggable local / memory / S3 / GCS backends |
| `StorageAwareExperimentMemory` | Memory that reloads + persists via StorageBackend |
| `ArtifactRegistry` / `from_storage` | Local + remote manifest discovery (`*/manifest`) |
| `manifest_storage_key` | Canonical `{experiment}/manifest` layout |
| `RuntimeBlackboard` | Same-step intent conflict arbitration |
| `RuntimeResult` / `BridgeStepResult` | Step outcomes; honor `should_stop` |

## Package map (`src/wetrain/`)

| Path | Responsibility |
|------|----------------|
| `experiment.py` | Experiment builders, `foreign_adapter()` |
| `bridge.py` | `GenericTrainingBridge.observe_step` |
| `agent.py` / `agents/` | Agent protocol + built-ins (e.g. AdaptiveLR) |
| `agent_orchestrator.py` | Multi-agent coordination |
| `governance.py` | Intervention governance |
| `graph.py` / `checkpoint.py` | Graph + checkpoint sidecars |
| `distributed.py` | DDP/FSDP helpers, soft vs strict |
| `integrations/` | Foreign framework thin adapters |
| `autotrain/` | Research / trial outer loops |
| `cli/` | `wetrain` CLI / serve |

## Integrations map

| Module | Framework | Primary API |
|--------|-----------|-------------|
| `foreign.py` | any | `ForeignTrainerAdapter.report_step` |
| `pytorch.py` | raw torch | `PyTorchLoopAdapter` |
| `hf_trainer.py` | HF/TRL callbacks | shared callback core |
| `llamafactory.py` | LLaMA-Factory | `build_llamafactory_callback` |
| `yolo.py` | Ultralytics | `build_yolo_adapter`, `attach_yolo_callbacks` |
| `unsloth.py` | Unsloth/TRL | `build_unsloth_callback`, `attach_unsloth_callback` |
| `ms_swift.py` | MS-Swift | `build_ms_swift_callback`, `register_ms_swift_callback` |
| `research_runner.py` | outer HPO | `run_foreign_autotrain` |

## Distributed honesty

- Soft fallback: `world_size>1` without proper init may degrade to 1 process.
- `strict_distributed=True` hard-fails instead of silent fallback.
- FSDP/ZeRO full state_dict gather and DistributedSampler automation exist — still treat multi-node NCCL as **not production-certified** until verified on real clusters.

## Test & demo anchors

| Concern | Files |
|---------|-------|
| Foreign unit | `tests/unit/test_foreign_adapters.py`, `test_unsloth_ms_swift_adapters.py` |
| Foreign e2e | `tests/integration/test_foreign_framework_e2e.py` |
| Demos | `examples/foreign_adapter_demo.py`, `yolo_wetrain_demo.py`, `hf_trainer_wetrain_demo.py`, `unsloth_wetrain_demo.py`, `ms_swift_wetrain_demo.py` |
| Batch verify | `scripts/verify_foreign_trainers.py` |

## Version / status snapshot

- Version ~0.6.x (check `src/wetrain/__init__.py` / package metadata)
- Best fit: local experiments, small PyTorch, RL supervision, foreign integration prototypes
- Not claimed ready: multi-machine NCCL soak, DeepSpeed Stage 2/3 production
