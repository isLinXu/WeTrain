# WeTrain recipes

## 1) Framework-owned loop (preferred for foreign trainers)

```python
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations import PyTorchLoopAdapter  # or ForeignTrainerAdapter

exp = (
    Experiment("run")
    .artifacts("artifacts/run")
    .optimizer("adamw", learning_rate=2e-4)
    .goal(primary_metric="loss", direction="min", max_steps=1000)
    .interventions(
        InterventionPolicy.learning_rate(
            max_calls=8, cooldown_steps=5, min_lr=1e-6, max_lr=1e-2
        )
    )
    .agent(AdaptiveLRAgent(patience=5, reduce_factor=0.5))
)
adapter = exp.foreign_adapter(optimizer=optimizer)  # or PyTorchLoopAdapter(...)

for step, batch in enumerate(loader, start=1):
    loss = train_one_step(batch)
    result = adapter.report_step(
        {"loss": float(loss)},
        step=step,
        learning_rate=optimizer.param_groups[0]["lr"],
        grad_norm=grad_norm,
    )
    if result.should_stop:
        break

final = adapter.finish()
```

## 2) HF / LLaMA-Factory callback

```python
from wetrain.integrations import build_hf_trainer_callback, build_llamafactory_callback

cb = build_hf_trainer_callback(exp.bridge(), optimizer=optimizer, log_every=1)
# trainer.add_callback(cb)
# or: build_llamafactory_callback(...)
```

## 3) PyTorch Lightning callback and resume

```python
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy, build_lightning_callback

exp = (
    Experiment("lightning-run")
    .artifacts("artifacts")
    .optimizer("adam", learning_rate=1e-3)
    .goal(primary_metric="loss", direction="min", max_steps=100)
    .interventions(InterventionPolicy.learning_rate(max_calls=5, cooldown_steps=2, min_lr=1e-6, max_lr=1e-2))
    .agent(AdaptiveLRAgent(patience=3))
)
control = build_lightning_callback(exp.foreign_adapter())
checkpoints = ModelCheckpoint(every_n_train_steps=20, save_top_k=-1)
trainer = pl.Trainer(callbacks=[control, checkpoints])  # observe before checkpoint save
trainer.fit(model, train_dataloaders=loader)
# In a fresh process, rebuild the same experiment/model/trainer and resume:
# trainer.fit(model, train_dataloaders=loader, ckpt_path="path/to/checkpoint.ckpt")
```

Use the same experiment name and artifact path for resume. Lightning owns model,
optimizer, scheduler, and loop state; WeTrain restores its matching Agent and
governance sidecar. The CPU single-device regression verifies step 2 → step 4;
it does not establish distributed Lightning or arbitrary data-loader cursor
recovery. See `docs/WeTrain_LIGHTNING_NATIVE_CONTROL_2026-11-14.md`.

## 4) YOLO

```python
from wetrain.integrations import attach_yolo_callbacks, build_yolo_adapter

cb = build_yolo_adapter(exp.bridge())
attach_yolo_callbacks(yolo_model, cb)
# yolo_model.train(...)
```

Simulated (no ultralytics): `PYTHONPATH=src python examples/yolo_wetrain_demo.py`  
Real: `PYTHONPATH=src python examples/yolo_wetrain_demo.py --real`

Outer-loop lr0 sweep (autotrain):

```bash
PYTHONPATH=src python examples/yolo_autotrain_demo.py --real --objective map50 --epochs 1 --trials 0.001,0.01
```

A/B effectiveness (baseline observe-only vs WeTrain LR governance):

```bash
PYTHONPATH=src python examples/yolo_ab_compare_demo.py            # simulated
PYTHONPATH=src python examples/yolo_ab_compare_demo.py --real --epochs 2
```

Use `optimizer=SGD` inside the demos so Ultralytics does not ignore `lr0` via `optimizer=auto`.
`effective=true` means intervention/observability checks passed — not that mAP beat Ultralytics defaults.

## 5) Unsloth / TRL

```python
from wetrain.integrations import attach_unsloth_callback, build_unsloth_callback

cb = build_unsloth_callback(exp.bridge(), optimizer=optimizer)
# SFTTrainer(..., callbacks=[cb])  or attach_unsloth_callback(trainer, cb)
```

Demo (simulated): `PYTHONPATH=src python examples/unsloth_wetrain_demo.py`

## 6) MS-Swift

```python
from wetrain.integrations import build_ms_swift_callback, register_ms_swift_callback

cb = build_ms_swift_callback(exp.bridge(), optimizer=optimizer)
key = register_ms_swift_callback(exp.bridge(), optimizer=optimizer)
# swift sft ... --callbacks <key>
```

Demo: `PYTHONPATH=src python examples/ms_swift_wetrain_demo.py --register`

## 7) Outer-loop HPO (trial search)

```python
from wetrain.integrations import ForeignTrialConfig, run_foreign_autotrain

report = run_foreign_autotrain(
    question="Which hyp wins?",
    trials=[
        ForeignTrialConfig(name="a", params={"lr0": 0.01}),
        ForeignTrialConfig(name="b", params={"lr0": 0.001}),
    ],
    launch=lambda params: run_once(params),
    primary_metric="loss",
    direction="min",
)
```

## 8) WeTrain-owned loop

```python
from wetrain import AdaptiveLRAgent, Experiment

def training_step(ctx):
    # read graph nodes; compute loss; return metrics
    return {"metrics": {"loss": loss}}

result = (
    Experiment("owned")
    .goal(primary_metric="loss", direction="min", max_steps=100)
    .agent(AdaptiveLRAgent())
    .run(training_step)
)
```

## 9) Multi-phase StageMachineAgent

```python
from wetrain import Experiment, InterventionPolicy, StageMachineAgent

exp = (
    Experiment("fsm-lr")
    .optimizer("adamw", learning_rate=2e-4)
    .goal(primary_metric="loss", direction="min", max_steps=1000)
    .interventions(InterventionPolicy.learning_rate(max_calls=12, cooldown_steps=2, min_lr=1e-6, max_lr=1e-2))
    .agent(StageMachineAgent(warmup_steps=50, plateau_patience=5, aggressive_factor=0.25))
)
```

Demo: `PYTHONPATH=src python examples/stage_machine_agent_demo.py`

Phases publish to `state.diagnostics["stage_machine"]` for read-only sharing.

## 10) Inter-agent SharedAgentBus

```python
from wetrain import (
    Experiment,
    SharedPhaseAwareLRAgent,
    SharedTopic,
    StageMachineAgent,
    read_stage_machine,
)

Experiment("shared")
  .agent(StageMachineAgent(warmup_steps=20, plateau_patience=4))
  .agent(SharedPhaseAwareLRAgent(allowed_phases=("plateau_watch",), min_stall_steps=2))

# Inside a custom agent.decide:
# typed = read_stage_machine(self._shared, state=state)
# if typed and typed.phase == "warmup": return None
```

Well-known topics (`SHARED_SCHEMA_VERSION`):
- `SharedTopic.STAGE_MACHINE` / `AGENT_LIFECYCLE` — agents publish
- `SharedTopic.GOVERNANCE` / `HALT_INTENT` — orchestrator publishes each decide cycle

```python
from wetrain import read_governance, read_halt_intent

# gov = read_governance(self._shared, state=state)
# halt = read_halt_intent(self._shared, state=state)
```

Invalid known payloads are soft-rejected into `diagnostics["agent_shared_meta"]["rejections"]`.

Demo: `PYTHONPATH=src python examples/agent_shared_bus_demo.py`

## 10) Storage backends (checkpoint / memory / manifest)

```bash
pip install 'wetrain[storage]'          # s3 + gcs
# or: pip install 'wetrain[storage-s3]' / 'wetrain[storage-gcs]'
```

```python
from wetrain import StorageConfig, build_memory_storage

# Aliases: in_memory → memory; bucket required for s3/gcs
cfg = StorageConfig(backend_type="s3", bucket="my-bucket", prefix="runs/exp1/")
storage = cfg.create_backend()
memory = build_memory_storage("exp1", storage=storage)  # reloads existing keys
# Checkpoints + StorageAwareExperimentMemory + save_manifest mirror use the same backend.
# ArtifactRegistry can scan storage manifests; SQLite memory remains local-first.
registry = ArtifactRegistry.from_storage(storage)  # or ArtifactRegistry(root, storage=storage)
# Keys: {experiment}/manifest  (see manifest_storage_key)

# CLI:
# PYTHONPATH=src python -m wetrain.cli artifacts list \
#   --root artifacts/live_control_plane \
#   --storage-root artifacts/live_control_plane/_storage
# PYTHONPATH=src python examples/live_control_plane_demo.py
```

## Verify commands

```bash
# Foreign endpoints batch
.venv/bin/python scripts/verify_foreign_trainers.py

# Fast gate + foreign endpoints
.venv/bin/python scripts/validate_dev.py --foreign

# Focused tests
.venv/bin/python -m pytest tests/unit/test_foreign_adapters.py \
  tests/unit/test_unsloth_ms_swift_adapters.py \
  tests/integration/test_foreign_framework_e2e.py -q

# Dev gate (full = pytest + foreign)
.venv/bin/python scripts/validate_dev.py
.venv/bin/python scripts/validate_dev.py --full
```

## New adapter scaffold

1. Add thin module under `src/wetrain/integrations/<name>.py`
2. Reuse `ForeignTrainerAdapter` or `hf_trainer` callback core
3. Export in `integrations/__init__.py` and lazy map in `wetrain/__init__.py` if public
4. Add simulated example under `examples/`
5. Add unit tests; extend `scripts/verify_foreign_trainers.py`
6. Document recipe in `docs/integration-guide.md`
