# WeTrain API Reference

> Version: 0.1.4
> This document covers the core public API of WeTrain — the Agent-native Training OS.

---

## Import surface

The stable user-facing API is the top-level `wetrain` package (for example,
`from wetrain import Experiment, InterventionPolicy`). Flat modules such as
`wetrain.torch_adapter` remain compatibility shims for existing integrations.
New internal code should import implementation types from their domain
subpackage (`wetrain.core`, `wetrain.governance`, `wetrain.orchestration`,
`wetrain.torch`, or `wetrain.integrations`) rather than adding new flat-module
surface. Direct imports of reachable flat shims still work, but emit a
`FutureWarning` naming the canonical replacement. The legacy `wetrain.backends`
package is also a deprecated compatibility layer. The stability tiers, freeze
rules, and deprecation sequence are defined in
[public-api-surface.md](public-api-surface.md).

### TrainingGuard

`protect(target, *, max_grad_norm=None, lr_factor=1.0, recovery_steps=2, rollback=False, policy=None) -> TrainingGuard`

Added in v0.1.4. Install the [native update guard](integration-guide.md#protect-native-training) before training.
The guard is independent of `attach`. It records the last 100 outcomes in memory and writes no files.

| Option | Contract |
| --- | --- |
| `target` | One native PyTorch SGD, Adam or AdamW, a Hugging Face Trainer, TRL SFTTrainer or automatic Lightning Trainer. Trainer binding is deferred until the optimizer exists. |
| `max_grad_norm` | Optional positive finite upper bound on the global L2 norm of the optimizer's gradients. Equality passes. NaN and infinity always veto. |
| `lr_factor` | Multiplier in (0, 1] for the first healthy update after a fault. The default disables scaling. |
| `recovery_steps` | Positive integer number of accepted updates at reduced LR. Attempted writes that are vetoed or restored restart the window. Empty steps leave it unchanged. |
| `policy` | Optional `InterventionPolicy` for `adjust_learning_rate`. Each group is checked before any is written. If one fails, the host rates apply to all groups and `lr_reason` reports the denial. A temporary change uses one budget call per step, including if a later rollback occurs. |
| `rollback` | With `True`, copy parameters and per-parameter optimizer state before every accepted write. Restore both on non-finite values or a native exception. Exceptions still propagate. A corrupt starting snapshot raises `FloatingPointError`. |

Inspect `guard.framework`, `attempts`, `committed`, `skipped` (including calls with no gradients), `restored` and `last_committed`.
`guard.summary()` contains the counters and a copy of `history`. Each event has a one-based attempt `step`, `status`
(`committed`, `skipped`, `restored` or `failed` on an unrecovered exception), `reason`, `grad_norm`, `lr_scale` and
the first group's effective `learning_rate`. A non-finite norm or an unapplied learning rate is represented by `None`.
Use a `with` block for exception-safe removal or call `guard.detach()`. A second guard on the same target raises `ValueError`.

### `attach(target, *, log_path=None) -> TrainingMonitor`

Added in v0.1.3 as `wetrain.attach`. Pass a PyTorch
optimizer with step post-hooks, a Transformers Trainer, a TRL SFTTrainer or
a Lightning Trainer. The observer does not set a step limit, modify learning
rates, request a stop or change checkpoint policy. No file is written by
default. See [native training examples](integration-guide.md#observe-native-training).

| Member | Meaning |
| --- | --- |
| `framework` | `pytorch`, `huggingface`, `trl` or `lightning` |
| `steps` | Number of optimizer step calls since attachment for raw PyTorch, or the trainer's current global step |
| `observations`, `last_logged_step` | Training observations captured and their latest step (`None` before the first sample) |
| `last_metrics` | Copy of the latest scalar metrics, with the first parameter group's LR when the trainer omits it |
| `non_finite_steps` | Count of observations with any non-finite scalar |
| `recording_error` | `None` on success. An I/O failure after training starts issues a warning and disables file recording while in-memory observation continues |
| `summary()` | Dictionary containing the fields above |
| `detach()` | Idempotent removal of this hook or callback. A `with` block detaches on exit |

Use a fresh JSONL path for each run. Attaching twice to the same object
with the same options returns the existing monitor. Detach before changing
paths or starting a separate run. Existing nonempty files and conflicting
active paths in the same process raise `FileExistsError`. Use an independent
file for each process. Unsupported targets raise `TypeError`.

### Tracking helpers

Tracking helpers are advanced extension API and should be imported from the canonical operations package:

```python
from wetrain.ops.tracking import TrackerHub, WandBTracker, SwanLabTracker, TensorBoardTracker
```

The legacy `wetrain.backends.tracking` path remains only as a deprecated compatibility shim.

---

## Core Classes

### `Experiment`

The base experiment builder. Use it to declaratively construct a training graph, attach agents, and wire a step function.

```python
from wetrain import Experiment

exp = Experiment("my-exp")
exp.model("model", backend="pytorch")
exp.optimizer("adam", learning_rate=0.001)
exp.metric("loss")
exp.goal(max_steps=1000, primary_metric="loss")
```

**Key methods**

| Method | Description |
|--------|-------------|
| `.model(name, **config)` | Add a model node to the graph. |
| `.optimizer(name, **config)` | Add an optimizer node. |
| `.dataset(name, **config)` | Add a dataset node. |
| `.metric(name, **config)` | Add a metric node. |
| `.agent(agent)` | Attach a `BaseAgent` subclass. |
| `.goal(**config)` | Set the training goal (max steps, target metric, etc.). |
| `.runtime(step_fn)` | Provide a custom step function. |
| `.artifacts(path)` | Set the artifact output directory. |
| `.run()` | Execute the experiment. |

`Goal` requires a non-empty `primary_metric`, `direction="min"` or `"max"`,
a positive integer `max_steps`, and a non-negative integer `steps_per_epoch`
(`0` disables epoch events). `target` may be `None`; otherwise it must be a
finite real number. Non-finite primary-metric observations remain in telemetry
and history for diagnostics and recovery agents, but do not update best-metric or
goal-progress state.

---

### `TorchExperiment`

Subclass of `Experiment` that wires native PyTorch components into the runtime. This is the recommended entry point for PyTorch users.

```python
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from wetrain import TorchExperiment

model = nn.Linear(10, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
dataset = TensorDataset(torch.randn(100, 10), torch.randint(0, 2, (100,)))
dataloader = DataLoader(dataset, batch_size=8)
loss_fn = nn.CrossEntropyLoss()

exp = TorchExperiment("torch-exp")
exp.torch(
    model=model,
    optimizer=optimizer,
    dataloader=dataloader,
    loss_fn=loss_fn,
    device="cpu",
)
exp.goal(max_steps=100, primary_metric="loss")
exp.run()
```

**Key methods**

| Method | Description |
|--------|-------------|
| `.torch(...)` | Wire PyTorch components; `data_state_provider` enables explicit data-state recovery. The opt-in `replay_worker_rng_state=True` adds epoch-boundary worker RNG replay for a finite map-style DataLoader with non-persistent workers, `in_order=True`, and an explicit CPU generator; it also requires `capture_rng_state=True` and a provider, and remains single-process only. Intermediate checkpoint writes are deferred to the next completed loader epoch. `capture_rng_state=True` stores process Python/NumPy (when installed) and PyTorch CPU/current-device RNG; DDP checkpoints store each rank's process RNG and require all ranks to participate with the same world size. `auxiliary_loss_weights` controls differentiable auxiliary losses. |
| `.torch_adapter` | Access the underlying `TorchRuntimeAdapter`. |
| `.export_execution_spec(agent_codecs=None, model_codecs=None, optimizer_codecs=None, scheduler_codecs=None, loss_codecs=None, dataset_codecs=None)` | Export a serializable `TorchExecutionSpec`, including reconstructible built-in and explicitly registered custom models, optimizers, schedulers, losses, datasets, and Agents, `InterventionPolicy`, `RollbackPolicy`, and static `AgentPolicyAdapter` options. Specs store codec IDs and JSON-native configuration; Agent instance state and adapter feedback history start fresh. |
| `.run_distributed(agent_codecs=None, model_codecs=None, optimizer_codecs=None, scheduler_codecs=None, loss_codecs=None, dataset_codecs=None)` | Spawn a DDP run from the exported spec. Custom codec classes and functions must be importable at module scope. |

Custom Agents can participate in JSON specs and spawned DDP runs through an
explicit codec. The encoder output must match the Agent's declared static
checkpoint identity, and its builder must reconstruct the exact registered
type. The spec never imports a class or executes code named by JSON.

```python
from wetrain import BaseAgent, TorchAgentCodecRegistry

class QualityGateAgent(BaseAgent):
    name = "quality-gate"

    def __init__(self, threshold: float):
        self.threshold = float(threshold)
        self._set_checkpoint_config({"threshold": self.threshold})


def encode_quality_gate(agent: BaseAgent) -> dict[str, float]:
    return {"threshold": agent.threshold}


def build_quality_gate(config: dict[str, float]) -> BaseAgent:
    return QualityGateAgent(**config)


agent_codecs = TorchAgentCodecRegistry().register(
    "my_project.quality_gate.v1",
    QualityGateAgent,
    encode_config=encode_quality_gate,
    build=build_quality_gate,
)
spec = exp.export_execution_spec(agent_codecs=agent_codecs)
result = exp.run_distributed(agent_codecs=agent_codecs)
```

Custom optimizers use `TorchOptimizerCodecRegistry`. The codec stores JSON
constructor configuration and the ordered model parameter names in each
optimizer group, while the optimizer `state_dict` carries per-parameter state
such as momentum. Rebuilding checks the exact optimizer type, encoded config,
and group layout before loading state. Builders receive parameter groups as
lists of model `Parameter` objects, so they can preserve group-specific options.

```python
from torch.optim import SGD
from wetrain import TorchOptimizerCodecRegistry

class ScaledSGD(SGD):
    def __init__(self, params, *, scale: float, **kwargs):
        self.scale = scale
        super().__init__(params, **kwargs)

def encode_scaled_sgd(optimizer):
    return {
        "scale": optimizer.scale,
        "lr": optimizer.param_groups[0]["lr"],
        "momentum": optimizer.param_groups[0]["momentum"],
    }

def build_scaled_sgd(parameter_groups, config):
    return ScaledSGD(
        [{"params": group} for group in parameter_groups],
        scale=config["scale"],
        lr=config["lr"],
        momentum=config["momentum"],
    )

optimizer_codecs = TorchOptimizerCodecRegistry().register(
    "my_project.scaled_sgd.v1",
    ScaledSGD,
    encode_config=encode_scaled_sgd,
    build=build_scaled_sgd,
)
spec = exp.export_execution_spec(optimizer_codecs=optimizer_codecs)
result = exp.run_distributed(optimizer_codecs=optimizer_codecs)
```

All optimized parameters must belong to the serialized model so their group
membership can be restored by name. Module-level optimizer classes and codec
functions are required for spawn workers. As with other codecs, the registry is
trusted caller code; loaded specs never import an optimizer class from JSON.
Pass the same registry to `run_spec(spec, optimizer_codecs=...)` or
`run_distributed_spec(spec, optimizer_codecs=...)` when running a saved spec.

Custom learning-rate schedulers use `TorchSchedulerCodecRegistry`. A scheduler
codec stores JSON constructor configuration and the scheduler `state_dict`;
reconstruction verifies the exact scheduler type, configuration and binding to
the restored optimizer before and after loading state. Only the scheduler codec
IDs referenced by a spec are sent to spawned workers.

```python
from torch.optim.lr_scheduler import StepLR
from wetrain import TorchSchedulerCodecRegistry

class ScaledStepLR(StepLR):
    def __init__(self, optimizer, *, step_size: int, gamma: float, scale: float):
        self.scale = float(scale)
        super().__init__(optimizer, step_size=step_size, gamma=gamma * self.scale)

def encode_scaled_step_lr(scheduler):
    return {
        "step_size": scheduler.step_size,
        "gamma": scheduler.gamma / scheduler.scale,
        "scale": scheduler.scale,
    }

def build_scaled_step_lr(optimizer, config):
    return ScaledStepLR(optimizer, **config)

scheduler_codecs = TorchSchedulerCodecRegistry().register(
    "my_project.scaled_step_lr.v1",
    ScaledStepLR,
    encode_config=encode_scaled_step_lr,
    build=build_scaled_step_lr,
)
spec = exp.export_execution_spec(scheduler_codecs=scheduler_codecs)
result = exp.run_distributed(scheduler_codecs=scheduler_codecs)
```

Define scheduler classes and codec functions in an importable module for
spawned runs. The same trusted registry is required when loading a saved spec
with `run_spec(spec, scheduler_codecs=...)` or
`run_distributed_spec(spec, scheduler_codecs=...)`. A scheduler's LR mutation
governance remains separate from this reconstruction codec.

For spawn-based runs, define the Agent class and `build` function in an
importable module. Register trusted code in the caller; do not load codecs from
untrusted specs. Distributed runs call `build` during parent-side preflight and
once per worker, so keep it deterministic and side-effect-free. Mutable Agent
state must be initialized by the builder because execution specs carry
constructor configuration, not a live Agent snapshot. Loaded specs can also be
run with `run_spec(spec, agent_codecs=agent_codecs)` or
`run_distributed_spec(spec, agent_codecs=agent_codecs)`.

Custom `nn.Module` architectures use `TorchModelCodecRegistry`. The codec owns
the complete architecture for its module node; WeTrain serializes its JSON
configuration and `state_dict`, then checks the exact type and configuration
after rebuilding it. A custom module inside `nn.Sequential` can be registered
as one codec while the surrounding sequence remains structural.

```python
from torch import nn
from wetrain import TorchModelCodecRegistry

class EncoderModel(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.encoder = nn.Linear(32, hidden_size)
        self.head = nn.Linear(hidden_size, 4)

    def forward(self, inputs):
        return self.head(self.encoder(inputs))


def encode_encoder_model(model: nn.Module) -> dict[str, int]:
    return {"hidden_size": model.hidden_size}


def build_encoder_model(config: dict[str, int]) -> nn.Module:
    return EncoderModel(**config)


model_codecs = TorchModelCodecRegistry().register(
    "my_project.encoder_model.v1",
    EncoderModel,
    encode_config=encode_encoder_model,
    build=build_encoder_model,
)
spec = exp.export_execution_spec(model_codecs=model_codecs)
result = exp.run_distributed(model_codecs=model_codecs)
```

Define model classes and codec functions in an importable module for spawned
runs. The registry executes trusted caller-provided code; the spec itself never
selects or imports a Python class. Loaded specs can use
`run_spec(spec, model_codecs=model_codecs)` or
`run_distributed_spec(spec, model_codecs=model_codecs)`.

Custom loss modules use `TorchLossCodecRegistry`. The codec describes
constructor configuration; buffers and frozen parameters are stored in the
loss `state_dict`. Execution specs reject trainable loss parameters because
optimizer parameter ownership is currently represented for the model only.

```python
from torch import nn
from wetrain import TorchLossCodecRegistry

class ScaledMSELoss(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = float(scale)

    def forward(self, predictions, targets):
        return (predictions - targets).square().mean() * self.scale

def encode_scaled_mse(loss_fn: nn.Module) -> dict[str, float]:
    return {"scale": loss_fn.scale}

def build_scaled_mse(config: dict[str, float]) -> nn.Module:
    return ScaledMSELoss(**config)

loss_codecs = TorchLossCodecRegistry().register(
    "my_project.scaled_mse.v1",
    ScaledMSELoss,
    encode_config=encode_scaled_mse,
    build=build_scaled_mse,
)
spec = exp.export_execution_spec(loss_codecs=loss_codecs)
result = exp.run_distributed(loss_codecs=loss_codecs)
```

Define loss classes and codec functions in an importable module for spawned
runs. The builder runs during parent-side preflight and in each worker, so keep
it deterministic and side-effect-free. The codec is trusted caller code; the
spec never imports code named by JSON. Loaded specs can use
`run_spec(spec, loss_codecs=loss_codecs)` or
`run_distributed_spec(spec, loss_codecs=loss_codecs)`.

Custom map-style datasets use `TorchDatasetCodecRegistry`. The spec stores the
codec ID, JSON configuration and expected dataset length; it does not inline
samples. Put a stable data version or manifest identifier in the configuration
so each worker can resolve the same source.

```python
from pathlib import Path
from torch.utils.data import Dataset
from wetrain import TorchDatasetCodecRegistry

class ManifestDataset(Dataset):
    def __init__(self, manifest: str, revision: str):
        self.manifest = manifest
        self.revision = revision
        self.rows = read_manifest(Path(manifest), revision)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return load_training_example(self.rows[index])

def encode_manifest_dataset(dataset: Dataset) -> dict[str, str]:
    return {"manifest": dataset.manifest, "revision": dataset.revision}

def build_manifest_dataset(config: dict[str, str]) -> Dataset:
    return ManifestDataset(**config)

dataset_codecs = TorchDatasetCodecRegistry().register(
    "my_project.manifest_dataset.v1",
    ManifestDataset,
    encode_config=encode_manifest_dataset,
    build=build_manifest_dataset,
)
spec = exp.export_execution_spec(dataset_codecs=dataset_codecs)
result = exp.run_distributed(dataset_codecs=dataset_codecs)
```

Define the dataset class and codec functions in an importable module. Workers
rebuild the dataset from trusted caller code and verify its exact type,
configuration and length. `IterableDataset`, custom batch samplers, collators,
worker initialization hooks and explicit DataLoader generators are not
representable in execution specs; direct `TorchExperiment.run()` remains
available for those Managed Torch loaders.

### REST AutoTrain (`POST /autotrain`)

The server accepts model, dataset, optimizer and loss specs and runs the
requested learning-rate candidates through a small, single-process Torch sweep.
The `seed` field resets Python, NumPy (when installed), and PyTorch global RNGs
to the same value for every candidate, then restores their caller states after
each run. This makes global-RNG model initialization and default data shuffling
comparable across candidate order; factories using private generators must seed
those generators themselves.
`execution_spec` is an optional `ExecutionConfig` object; it defaults to the
single-process configuration. DDP, FSDP and DeepSpeed execution are rejected by
this endpoint, as are unsupported execution modes or backends. `optimizer_spec`
selects the actual supported optimizer and its constructor arguments; each
candidate learning rate overrides only its `lr` value. When provided,
`scheduler_spec` builds and attaches the requested Torch scheduler to every
candidate and owns the per-step learning-rate schedule. It cannot be combined
with `warmup_steps` or `gradient_max_norm`; the default adaptive LR agent is
disabled for scheduled runs to avoid competing LR writers.

Unsupported component types or invalid constructor configuration return HTTP
422. HTTP 200 means the sweep request ran; callers should still inspect
`report.passed` and `best_run`, since individual runtime failures are reported
inside the research report.

`POST /spec/run` uses the same in-process training lane. Both endpoints run the
full spec construction and training work in a worker thread, one job at a time
per server process; health and other async control requests remain schedulable
while training runs. Queued training requests wait for that slot. Disconnecting
the HTTP client does not cancel an already-running training thread.

```json
{
  "name": "cpu-sweep",
  "device": "cpu",
  "max_steps": 10,
  "candidate_learning_rates": [0.03, 0.01],
  "model_spec": {"module_type": "Linear", "init_kwargs": {"in_features": 1, "out_features": 1}},
  "optimizer_spec": {"optimizer_type": "SGD", "init_kwargs": {"lr": 0.1, "momentum": 0.9}},
  "loss_spec": {"loss_type": "MSELoss"},
  "dataset_spec": {
    "dataset_type": "TensorDataset",
    "tensors": {"inputs": [[1.0], [2.0]], "targets": [[2.0], [4.0]]}
  },
  "scheduler_spec": {"scheduler_type": "StepLR", "init_kwargs": {"step_size": 5, "gamma": 0.5}}
}
```

Managed `DistributedSampler` iteration honors a caller-configured starting epoch
and advances epoch before worker prefetch. Without an explicit provider, weights
restore restarts the currently configured sampler epoch from its beginning. For
single-process `DataLoader(num_workers=0)` runs, `data_state_provider` can store
and restore the next-data-item state; DDP stores and restores rank-local provider
state when every rank participates in checkpointing with a matching provider and
the same process-group size.
DDP checkpoint saves must be called on every rank. In the verified DDP path,
`RuntimeCore` collectively checks each rank's optional `checkpoint_ready()`
result before weight export: any false result skips the checkpoint everywhere,
and an exception fails everywhere without entering export.
The async Agent worker safety check in `save_checkpoint()` follows the same
all-rank rule: any false result skips the save, while a rank-local exception
fails everywhere before export.
rank-local model, optimizer, and scheduler snapshot errors are synchronized
before data/RNG collectives; writer serialization and sidecar persistence
failures are then reported to every rank. CPU Gloo fault-injection tests cover
those failure boundaries.
`RuntimeCore` also coordinates rank-zero `CheckpointManager` publication; a
distributed backend must satisfy the public `DistributedCheckpointCoordinator`
protocol from `wetrain`. Its `coordinate_checkpoint_readiness(bool)` method
returns the all-rank result, or checkpoint publication fails closed.
This rank-local path requires `num_workers=0` and does not support FSDP or
DeepSpeed. The opt-in `replay_worker_rng_state=True`
supports a restricted multi-worker replay at completed epoch boundaries, as
described in the integration guide. Implement `state_dict()`, a side-effect-free
`validate_state_dict(state)`, and `load_state_dict(state)`; state must be a
JSON-native dictionary. The provider must verify dataset/sampler identity before
model weights are loaded. See [Managed native checkpoint recovery](integration-guide.md#managed-native-checkpoint-recovery).

`GeneratorStateBundle` is a helper for provider-owned independent RNG objects.
It stores named `random.Random`, `numpy.random.Generator`, and
`torch.Generator` states in a versioned JSON-native mapping. Put
`bundle.state_dict()` in the provider snapshot, validate it with
`bundle.validate_state_dict(state)`, and restore it with
`bundle.load_state_dict(state)`. It captures only the supplied generator
instances; RNG copies inside DataLoader workers remain outside the provider's
reach.

Managed checkpoints include a versioned native contract for optimizer types,
ordered parameter names/groups, scheduler configuration, LoRA and `requires_grad`.
`.resume()` reconstructs these objects before continuing training; the caller
still supplies the original model architecture, matching dtype, data and loss.
Built-in reconstruction covers SGD/Adam/AdamW and StepLR/CosineAnnealingLR.
An existing optimizer class is also trusted; other types require explicit
`checkpoint_factories=` passed to `.torch(...)` or `TorchComponents`:

```python
checkpoint_factories = {
    "torch.optim.adagrad.Adagrad": lambda groups, defaults:
        torch.optim.Adagrad(groups, **defaults),
    "torch.optim.lr_scheduler.ExponentialLR": lambda optimizer, config, state:
        torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=state["gamma"]),
}
```

Keys are fully qualified native class names. Optimizer factories receive
`(parameter_groups, saved_defaults)`; scheduler factories receive
`(restored_optimizer, saved_init_config, saved_state)`. WeTrain loads saved state
after construction and checks native type and scheduler binding. These trusted
caller functions are for checkpoint recovery, are not serialized, and do not
extend the supported mutation/rebuild set. A checkpoint never triggers an import
of an arbitrary class name. Custom scheduler/optimizer mutation support requires
its own contract.

Legacy sidecars without a native contract are rejected by default. For deliberate
migration only, construct the exact original native objects and call
`exp.torch_adapter.load_weights(path, allow_legacy=True)` (or
`load_weights_bytes(data, allow_legacy=True)`), then save a new checkpoint. This
opt-in cannot infer missing optimizer identity or model topology. See
[native recovery boundaries](integration-guide.md#managed-native-checkpoint-recovery).

For an existing experiment, stop concurrent writers and republish the migrated
bytes through its manager so the JSON's generation/hash stays valid:

```python
payload = manager.load_step(step)
data = manager.load_weights_bytes(step)
assert payload is not None and data is not None
# exp must already contain the exact legacy model/optimizer/scheduler structure.
exp.torch_adapter.load_weights_bytes(data, allow_legacy=True)
manager.save_with_weights(step, payload, exp.torch_adapter.save_weights_bytes())
```

---

### `CheckpointManager`

`CheckpointManager` is exported from `wetrain`. Managed Torch runtimes automatically
use versioned byte sidecars; foreign frameworks retain ownership of native checkpoints.
Every explicit checkpoint step must be a non-negative integer; booleans, floats,
and numeric strings are rejected before storage is touched. When a payload includes
top-level `step` or nested `state.step`, each value must satisfy the same contract
and match the published step.

| Method | Description |
|--------|-------------|
| `.save_with_weights(step, payload, data)` | Publish non-empty weight bytes under a unique generation, then publish JSON referencing that generation. Returns the JSON path or storage URI. |
| `.load_step(step)` | Read checkpoint JSON, including `torch_weights_ref` when versioned. |
| `.load_latest()` | Return `None` only for an empty checkpoint listing; raise if the listed latest object disappears or its JSON is invalid. |
| `.load_weights_bytes(step)` | Read and verify the currently published generation, or read the legacy fixed-name file for unversioned JSON. |
| `.load_referenced_weights(step, reference)` | Read and verify the exact generation from a previously loaded JSON payload. Raises `ValueError` on invalid reference, missing data, or size/hash mismatch. |
| `.weights_path_for_reference(step, reference)` | Validate a generation reference and obtain its local path; with storage this is only a logical path. |
| `.load_legacy_weights_bytes(step)` | Read only the fixed-name sidecar, without following the current JSON. |
| `.delete_step(step)` / `.prune_keep_last(n)` | Delete metadata and all generations of deleted steps. Run only when saves and restores are quiescent. |

`save` and `save_weights_bytes` remain available for legacy callers, but separate
calls do not provide paired publication. Keep the `torch_weights_ref` from the JSON
being restored instead of independently looking up the latest generation. Old
generations and uncertain-save orphans are retained until explicit cleanup; see
the [checkpoint contract](integration-guide.md#write-back-and-governance-contract)
for retention and storage guarantees. Byte APIs buffer a complete sidecar and hash
its contents, so budget memory and checksum time when using large checkpoints.

Automatic resume starts fresh only when checkpoint discovery returns no steps.
Once a candidate is selected, a missing/unreadable object, malformed JSON or
missing/invalid/mismatched step identity raises before training starts. Both
legacy flat integer `step` and current `state.step` are accepted; if both are
present they must agree with the selected object. Permission, transport and SDK
initialization errors propagate unchanged. See the
[storage error contract](integration-guide.md#storage-errors-and-automatic-resume).

---

### `GenericTrainingBridge`

`observe_step` returns `BridgeStepResult`, including the complete `mutations` list,
compatibility `last_mutation`, and a latched `should_stop` signal. Foreign adapters
default to LR-only write-back; see the [integration contract](integration-guide.md#write-back-and-governance-contract).
An explicit `step` must be a non-negative integer (booleans, floats, and numeric
strings are rejected). `step=None` increments the current step. Reporting a valid
lower step starts a new timeline, which supports deliberate rollback or replay.

Embed WeTrain agents into a training loop owned by another framework (e.g. Hugging Face `Trainer`, Lightning, or a custom loop).

```python
from wetrain import GenericTrainingBridge, Goal, Graph

bridge = GenericTrainingBridge(
    experiment_name="hf-bridge",
    graph=Graph(),
    goal=Goal(max_steps=1000, primary_metric="loss"),
)

# Inside your external training loop:
for step in range(1000):
    loss = external_train_step(...)
    result = bridge.observe_step(
        step=step,
        metrics={"loss": loss},
    )
    if result.should_stop:
        break
```

**Key methods**

| Method | Description |
|--------|-------------|
| `.observe_step(...)` | Report one externally executed train step to WeTrain. |
| `.state` | Current `TrainingState`. |
| `.graph` | Current `Graph`. |

#### PyTorch Lightning callback

`build_lightning_callback(adapter, metric_extractor=None, work_unit_extractor=None)` creates a lazy-loaded
Lightning `Callback` without making Lightning a required import. It observes
completed native optimizer updates from `trainer.global_step`, extracts scalar
metrics from `training_step` outputs (or a custom extractor), reads aggregated
`val_*` metrics at `on_validation_end`, and propagates WeTrain's cooperative
stop signal. A validation Goal should use the exact logged name, such as
`val_loss`; the pre-training sanity check does not trigger decisions. Place it
before `ModelCheckpoint` in the Trainer callback list.

The callback's checkpoint hooks pair a Lightning native checkpoint with the
exact WeTrain sidecar step. Resume through `Trainer.fit(..., ckpt_path=...)`
with the same experiment and artifact path; missing or mismatched sidecars fail
closed. Lightning owns model, optimizer, and loop state. See the
[integration recipe](integration-guide.md#pytorch-lightning) and
[CPU resume evidence](experiments/WeTrain_LIGHTNING_NATIVE_CONTROL_2026-11-14.md) and
[validation-control evidence](experiments/WeTrain_LIGHTNING_VALIDATION_CONTROL_2026-11-15.md).

---

### `BaseAgent`

The base interface for all training-supervision agents.

```python
from wetrain import BaseAgent, AgentDecision, TrainingState, Goal, Graph, MutationProvider

class MyAgent(BaseAgent):
    name = "my-agent"

    def observe(self, state: TrainingState) -> None:
        # Consume the latest state before a decision.
        pass

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if state.metric("loss") > 1.0:
            return AgentDecision(
                action="adjust_learning_rate",
                reason="loss too high",
                payload={"learning_rate": 0.001},
            )
        return None

    def observe_with_goal(self, state: TrainingState, goal: Goal) -> None:
        # Optional hook: inspect goal.primary_metric / goal.direction here.
        self.observe(state)

    def decide_with_goal(self, graph: Graph, state: TrainingState, goal: Goal) -> AgentDecision | None:
        # Optional hook: default implementation calls decide(graph, state).
        return self.decide(graph, state)

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])
```

**Lifecycle**

1. `observe(state)` — called every step before decision.
2. `decide(graph, state)` — return `AgentDecision` or `None`.
3. `apply(graph, mutations, decision)` — apply the decision via mutations.

Goal-aware agents may instead override `observe_with_goal(state, goal)` and
`decide_with_goal(graph, state, goal)`. Existing agents keep the original
method contract; WeTrain passes the active `Goal` through synchronous and
asynchronous execution, composition, and sandbox previews. Hooks receive
isolated `TrainingState` and `Goal` snapshots, so edits in `observe`, `decide`,
or `publish_shared` cannot change the active run.

`apply` receives a per-action `MutationProvider` view. Its `state`, `goal`,
`event_log`, and `graph` values are detached snapshots. Use mutation methods for
runtime changes: `request_stop()` is accepted only while applying an approved
`stop_training` decision, `mark_recovered()` only for `restore_checkpoint`,
`set_report()` only for `record_report`, and `set_diagnostic()` for non-control
telemetry. Reserved stop and recovery diagnostics can only be written by the
runtime's corresponding narrow methods.

```python
def apply(self, graph, mutations, decision):
    mutations.request_stop(decision.reason, status="max_steps_reached")
```

When an attached Agent declares resumable state or static configuration,
Managed checkpoint schema v3 records the full Agent tree's path, class and name.
An Agent can bind behavior-affecting static options with
`checkpoint_config()` returning a JSON-native dictionary or `None`; mismatches
fail before native weights are loaded. Stateful custom Agents implement JSON-native
`checkpoint_state()`, side-effect-free `validate_checkpoint_state(state)`, and
`load_checkpoint_state(state)`. Resume validates the full tree, declared
configuration fingerprints, and every saved state before loading native weights.
Managed checkpoints also store the `RuntimeAgentCoordinator` strategy class,
its JSON-native `CoordinationStrategy.checkpoint_config()`, and complete action
priority/resource maps. Built-in strategies declare this fingerprint; a custom
strategy must declare static configuration and remain stateless between calls
to use Managed checkpoint recovery. Resume rejects configuration drift before
loading native weights. Legacy checkpoints are accepted only when their agent
plan (or the default direct-Runtime path) proves the active built-in coordinator;
legacy custom action maps and unidentifiable strategies fail closed.
Built-in state recovery covers `StatefulAgent` lifecycle, `StageMachineAgent`,
adaptive/smoothed/gradient-statistics policies, `LLMAdvisorAgent` feedback,
`AgentPolicyAdapter`, the schedule/stop policies, and the safety guards' cooldowns.
Built-in Agents with decision-affecting constructor options save a JSON-native
configuration snapshot; the LLM client contributes its class and model name by
default, and custom clients may implement `checkpoint_config()` without including
credentials. Custom Agents should declare their own static configuration.
Stateless Agents that declare neither state nor configuration do not add an
Agent checkpoint contract. Legacy schema v1/v2 is migrated only when embedded
state or old flat configuration proves a match; otherwise resume fails closed.
Managed and `ForeignTrainerAdapter` WeTrain sidecars preserve active rollback
watches, their pre-intervention graph/state snapshot, and the owning Agent path.
Resume requires the same rollback policy and Agent identity, then binds the watch
to the new runtime timeline. Managed restore validates before loading native
weights; a foreign framework restores its native checkpoint first, then validates
the WeTrain sidecar before the next update. A fresh execution spec carries policy
configuration; it does not carry in-flight watches.
Foreign framework checkpoints remain native-framework-owned and must restore
their own Agent state outside this Managed contract.

---

## Cross-task Agent recommendations

`CompositeAgent` and `ChainedAgent` are exported from `wetrain`. A composite
evaluates children in order and uses the first decision; a chain snapshots each
child decision so the orchestrator can govern and apply the actions separately.
Both preserve nested child order when exported through a Torch execution spec.

`AgentComposer` ranks only the Agent instances supplied by the caller. For
`ExperimentMemory`, each persisted mutation outcome is scored against the
`TaskProfile` stored with the state record where that outcome first appeared;
unrelated task evidence therefore contributes less to recommendations. Legacy
records without a task profile retain their unweighted evidence. Recommendations
do not grant mutation permissions or bypass `InterventionPolicy`.

`MutationOutcome.causal_effect` is a direction-normalized short-window trend
comparison used as heuristic feedback. It is not a statistically identified
causal effect: overlapping interventions, data drift, noise, and other training
changes can influence the observed trajectory. Treat memory recommendations as
similar-case evidence, not proof that an action caused an improvement.

`TaskProfile.from_graph_and_goal(graph, goal)` captures goal direction and metric,
all model, dataset, optimizer, and scheduler descriptors, graph node kinds, and
typed, directed graph relationships, optional caller tags, and an optional
stable `backend_name`. The plural
`model_kinds`, `dataset_kinds`,
`optimizer_names`, and `scheduler_names` fields are stable, sorted tuples that
preserve repeated components. Singular fields remain as legacy representative
values, and profiles saved before these plural fields were added still load and
participate in similarity scoring. `graph_edges` stores stable signatures for
each typed relationship; similarity combines node-kind overlap with edge
multiset overlap, so rewired tasks do not appear structurally identical. Older
profiles without edge signatures retain the node-kind comparison. Component
similarity uses multiset Jaccard overlap, so a two-model task retains more
signal than whichever model happened to be inserted first. Similarity is a
transparent ranking weight, not a claim that two training tasks are
statistically equivalent. When a stable backend name is available, runtime
memory stores it in `backend_name`; backend identity contributes to similarity
only when both profiles specify one. Runtime memory reads specific names from
`BackendCapabilities`; manual recommendation targets can pass the same
`backend_name` argument. The generic `foreign` label is treated as unknown, so
legacy records remain usable without pretending their backend is known.

Memory snapshots also retain their process-local timeline identifier. Outcomes
keep the timeline where they were evaluated, so resumed snapshots do not count
copied diagnostics twice and a replayed mutation at the same numeric step remains
separate evidence. `ExperimentMemory.graph()` exposes timeline nodes and separates
overlapping step numbers while preserving the existing step IDs when there is no
collision.

---

## Built-in Agents

WeTrain ships with a rich set of built-in agents. Import them from `wetrain` directly.

### Safety Agents (`wetrain.agent_safety`)

| Agent | Purpose |
|-------|---------|
| `WarmupLRAgent` | Linearly ramp learning rate during warmup steps. |
| `GradientHealthAgent` | Reduce LR when gradient norm becomes non-finite or too large. |
| `GradientExplosionGuard` | Reduce LR when gradient statistics indicate an explosion. |
| `GradientClipAgent` | Governed, one-shot threshold update for Managed Torch gradient clipping. |
| `LossSpikeRollbackAgent` | Rollback to last checkpoint when loss spikes sharply. |
| `EarlyStoppingAgent` | Stop training when metric stops improving. |
| `PlateauLRDecayAgent` | Decay LR when metric plateaus (classic scheduler behavior). |

### Frozen learning-rate traces

`FrozenLRAgent(rates)` accepts the rates actually consumed by a reference run, one per reported training interval. Initialize the native optimizer with `rates[0]`. After report step 1 the Agent can request `rates[1]` for interval 2. Requests end after the final interval. Use the same report cadence when reusing a trace. The Agent indexes the schedule by absolute step on resume, and the complete trace participates in strict checkpoint configuration matching.

```python
from wetrain import Experiment, FrozenLRAgent, InterventionPolicy

rates = [0.08, 0.08, 0.04, 0.02]
exp = (Experiment("frozen-lr")
       .optimizer("sgd", learning_rate=rates[0])
       .interventions(InterventionPolicy.learning_rate(max_calls=2, min_lr=0.02, max_lr=0.08))
       .agent(FrozenLRAgent(rates)))
adapter = exp.foreign_adapter(optimizer=optimizer)
```

The trainer owns the optimizer and calls `report_step` after each interval. Supply a trace chosen on development data, and compare it with the online policy on fresh validation runs. Budgets, cooldowns, limits and native parameter-group ratios still apply to writes. Check the consumed rates when exact reproduction matters.

### Training Agents (`wetrain.agents.training`)

| Agent | Purpose |
|-------|---------|
| `AdaptiveLRAgent` | Reduce LR when improvement over the window is at most `min_delta` (default absolute units). With `threshold_mode="rel"`, the threshold is `min_delta * abs(first_window_metric)`. A zero starting value gives a zero threshold. Set `min_steps` (default 0) to defer the first eligible reduction until that reported step while collecting earlier observations. |
| `RecoveryAgent` | Restore checkpoint when runtime enters error state. |
| `ReportAgent` | Create structured summary at terminal run state. |
| `MemoryAgent` | Persist experiment lineage to local memory after each step. |

### Strategy Agents (`wetrain.agents.strategy`)

| Agent | Purpose |
|-------|---------|
| `CurriculumAgent` | Scale input difficulty when loss crosses threshold. |
| `HardSampleMiningAgent` | Increase weight on harder samples at runtime. |
| `SwitchOptimizerAgent` | Switch optimizer type based on training phase. |
| `SchedulerGammaAgent` | Adjust scheduler gamma when loss trend changes. |

### Stage Machine (`wetrain.agents.stage_machine`)

| Symbol | Purpose |
|--------|---------|
| `PolicyPhase` | Enum: `warmup` → `plateau_watch` → `aggressive_reduce` → `recover`. |
| `StageMachineAgent` | Multi-phase LR policy FSM on top of `StatefulAgent`; publishes `diagnostics["stage_machine"]`. |

### Inter-agent sharing (`wetrain.agent_shared`)

| Symbol | Purpose |
|--------|---------|
| `SharedTopic` | Well-known topics: `stage_machine`, `agent_lifecycle`, `governance`, `halt_intent`. |
| `SHARED_SCHEMA_VERSION` | Version for known payload shapes. |
| `StageMachineSharedPayload` / `AgentLifecycleSharedPayload` | Typed stage / lifecycle payloads. |
| `GovernanceSharedPayload` / `HaltIntentSharedPayload` | Intervention budget snapshot + stop intent. |
| `AgentSnapshot` | Immutable `(agent, topic, step, payload)` snapshot. |
| `SharedAgentBus` | Step-scoped publish/get bus (+ soft/strict validation + `meta()`). |
| `read_stage_machine` / `read_governance` / `read_halt_intent` | Resolve typed payloads from bus and/or diagnostics. |
| `SharedPhaseAwareLRAgent` | Example consumer: reduce LR only when shared phase is allowed. |

Orchestrator flow: **Pass A** observe + `publish_shared` → bus → **Pass B** `receive_shared_state` + decide → coordinate intents → apply.
System snapshots: orchestrator also publishes `governance` and `halt_intent` each decide cycle.
Diagnostics: `agent_shared` (topics) + `agent_shared_meta` (schema/rejections).
Coordination remains exclusive across overlapping resource paths: replacing the
`optimizer` conflicts with its LR, clipping, KL/entropy and scheduler controls,
while sibling paths such as LR and scheduler can proceed together. Even a custom strategy that
selects multiple independent Agents is normalized to one winning owner on each
overlap and emits the remaining intents as deferred/conflicted. An ordered
command bundle from one composed Agent stays intact; compatible LR intents must
be explicitly merged before write-back.
LR intents require an explicit finite numeric `learning_rate` before arbitration.
Malformed proposals are recorded as Agent coordination errors and removed from
the candidate set, so one invalid proposal cannot poison a compatible merge or
discard another Agent's valid control.
The lightweight plan preview applies the same finite, non-negative priority
validation and rejects empty Agent/action names; explicit plan priorities are
validated before sorting, so booleans and NaN cannot win a preview by ordering.
Proposals that are unapproved or still require approval do not participate in
resource arbitration and are listed separately as `approval_blocked`; they
cannot suppress a currently approved proposal for an overlapping resource.
The coordinated runtime follows the same eligibility rule in synchronous,
asynchronous, and primary-rank execution: it requests review for an unapproved
candidate that would otherwise be selected, excludes unapproved intents from
the executable arbitration, then resolves conflicts among eligible intents.
Other unapproved proposals are recorded as `agent_approval_blocked` without
creating losing-candidate review requests. When an eligible intent takes over a
resource from a candidate with a pending review, `agent_approval_fallback`
links that action and review ID to the controls selected for execution.
When an Agent returns explicit `proposals`, each entry must be a mapping with a
non-empty action and a declared `low`, `medium`, or `high` risk. Malformed rows,
unsupported fields, and invalid metadata fail with an indexed validation error
instead of disappearing from the plan.
The containing plan must be a mapping, `actions` must be a list of non-empty
strings, and `agent`, `strategy`, and `goal_metric` must be non-empty strings.
Legacy action aliases use the same default planning priority, risk, and approval
policy as their canonical actions.
During `AgentPlanner` previews, parent/child resource conflicts use the
underlying Agent instance identity rather than the display name. Two different
Agent instances with the same name still arbitrate against one another, while
the internal owner token is omitted from serialized proposals.
Pass `runtime_coordinator=` to `AgentPlanner.build()` or
`agent_coordinator=` to `Experiment.run()` / `TorchExperiment.run()` /
`Experiment.bridge()` to preview with the same coordinator used for execution.
This remains a proposal-level preview:
declared `metadata.payload` is available to the strategy, but dynamic decision
payloads are not inferred. LR preview also reads `metadata.learning_rate`; if
neither value is present, a neutral finite placeholder is used for merge
calculation, and the result marks this scope explicitly.

### Storage (`wetrain.storage` / `checkpoint` / `artifacts`)

| Symbol | Purpose |
|--------|---------|
| `StorageBackend` | Protocol: `save`/`load`/`list_keys`/`exists` (+ JSON helpers). |
| `LocalStorageBackend` / `InMemoryStorageBackend` | Local FS and in-process backends. |
| `S3StorageBackend` / `GCSStorageBackend` | Cloud backends (`wetrain[storage-s3]` / `[storage-gcs]`). |
| `StorageConfig` / `normalize_backend_type` | Factory + aliases (`in_memory`→`memory`; bucket required for s3/gcs). |
| `StorageAwareExperimentMemory` | Memory that `reload()`s from backend keys; `save_graph`/`load_graph` on storage. |
| `build_memory_storage` / `build_checkpoint_manager` | Wire memory/checkpoints to a backend. |
| `ArtifactRegistry` / `ArtifactRegistry.from_storage` | Scan local `**/manifest.json` and/or storage `*/manifest` keys. |
| `manifest_storage_key` | Canonical `{experiment}/manifest` key layout. |

`save_manifest()` writes local `manifest.json` and mirrors to `{experiment}/manifest` when a checkpoint storage backend is present. Hybrid registries prefer local manifests and attach `storage_key` when both exist.

### Module Agents (`wetrain.agents.modules`)

| Agent | Purpose |
|-------|---------|
| `FreezeModuleAgent` | Freeze selected modules when loss becomes unstable. |
| `UnfreezeModuleAgent` | Unfreeze modules once training stabilizes. |
| `InjectLoRAAgent` | Inject LoRA adapters into target modules. |
| `RemoveLoRAAgent` | Remove LoRA adapters and merge weights. |

### Prediction Agents (`wetrain.agents.prediction`)

| Agent | Purpose |
|-------|---------|
| `ExponentialSmoothingLRAgent` | Proactively adjust LR using exponential smoothing trend prediction. |

### LLM Agent (`wetrain.agents.llm`)

| Agent | Purpose |
|-------|---------|
| `LLMAdvisorAgent` | Ask an LLM for bounded training advice with safe action validation. |

### RL Agents (`wetrain.rl_agents`)

| Agent | Purpose |
|-------|---------|
| `KLDivergenceGuard` | Reduce LR when KL divergence exceeds threshold (PPO/GRPO). |
| `RewardCollapseRollbackAgent` | Rollback checkpoint when reward drops sharply. |
| `EntropyCollapseAgent` | Warn and adjust when policy entropy collapses. |

### Composite Agents (`wetrain.composite`)

| Agent | Purpose |
|-------|---------|
| `CompositeAgent` | Compose multiple agents with first-decision-wins semantics. |
| `ChainedAgent` | Snapshot all child decisions; govern and execute each leaf independently in order. |

---

## Common Data Types

### Distributed metrics and result types

`DistributedAggregationConfig`, `DistributedRunResult`, `MetricDivergence`, and
`RankResult` can be imported and used without PyTorch. Importing these
framework-neutral aggregation types does not load Torch codecs; only calling
`run_distributed_spec(...)` loads the PyTorch execution path. Foreign-framework
integrations can therefore reuse the distributed metric result types without
adding a PyTorch dependency.

### Backend capabilities and external native control bindings

Public imports: `ActionCapability`, `BackendCapabilities`, `DataWeightsBinding`,
`LearningRateBinding`, `NativeActionBinding`, `NativeControlBinding`, `UnsupportedActionError` from
`wetrain`.

`ActionCapability(action, supported, target, reason="", verification="declared",
write_point="unspecified")` describes one executable control action. `write_point`
states the native effect boundary. `verification="declared"` means the adapter
has a writable target; it does not prove that the framework consumed its value.
Generic foreign controls run synchronously inside `report_step()` and complete
before it returns. A `trainer_args.*` target reports framework-dependent
consumption because individual trainers may cache arguments at construction.
For a bound native control, `verification="readback"` confirms the value at the
bound target. The next framework update can consume live scalar controls;
`adjust_data_weights` instead reports
`first_native_sampler_draw_after_write_prefetch_dependent` because
already-prefetched draws may delay when the resulting batches reach training.
Its readback proves the mapping changed, not that queued batches were replaced.
Aliases normalize to the canonical governance action; duplicate canonical
declarations are rejected.
`BackendCapabilities(name, actions, loop_owner="framework", checkpoint_owner="framework",
observed_fields=(), stop_contract="unspecified", recovery_contract="unspecified")`
provides `for_action(name)`, `require(name)`, `contract_issues()`,
`require_complete_contract()`, JSON-compatible `to_dict()` (schema v2), and
`from_dict()` for schema-v1/v2 records. The full contract names observed state
paths, mutation effect points, who must honor stop signals, and the authoritative
recovery process. Schema-v1 declarations still load, but omitted fields are
reported as incomplete instead of being guessed. `RuntimeCore` surfaces such
omissions in `state.diagnostics["backend_contract_issues"]`. An undeclared action
is unsupported. A capability is not an intervention budget, human approval, or
evidence of model quality.
`from_dict()` requires an exact integer schema version and rejects unknown
top-level fields or non-mapping action rows so misspelled contracts cannot be
silently weakened during loading. Capability names, action names, targets,
observed paths, effect points, stop contracts and recovery contracts also reject
blank or padded identifiers.
`actions` and `observed_fields` accept only lists or tuples; a string or a
one-shot iterator is rejected instead of being consumed as declaration data.

`ForeignTrainerAdapter.capabilities()` derives a live profile from bound native
targets, allowed actions and the write-back enable flag. Its `capability_name`
defaults to `"foreign"`; built-in adapters report identities such as
`"pytorch-loop"`, `"huggingface"`, `"pytorch-lightning"`, `"ultralytics-yolo"`,
`"keras3"` and `"jax-optax"`. Pass `capability_name=` to
`Experiment.foreign_adapter()` or `ForeignTrainerAdapter` to label a custom
framework loop. This label distinguishes diagnostics but grants no write
authority. The profile is exposed in `state.diagnostics["backend_capabilities"]`
before agent decisions. The normal
governance path rejects unsupported proposals; MutationHandler checks the actual
mutation as well, including compound actions. Explicit custom backends can
implement `control_capabilities() -> BackendCapabilities` to use the same checks.
Third-party integrations should call `require_complete_contract()` in their
conformance tests. This checks declaration completeness; real no-intervention
equivalence and governed native-update tests are still required to prove that a
framework consumes the advertised write point.
Existing backends without that method retain their previous behavior; this is
not a claim that all legacy backends have complete capability declarations.

`ForeignTrainerAdapter.observe_error(exc)` reports an exception from the native
training loop and latches that adapter as failed. A control-plane sidecar alone
never sets `can_recover=True`: it cannot restore the framework's model, optimizer,
sampler or worker state. Restore the framework checkpoint and matching sidecar,
bind native targets, and construct a new adapter before resuming. The Lightning
callback records this automatically through its native `on_exception` hook; custom
loops should call `observe_error` from their exception handler. Late error reports
after a terminal stop or finish remain telemetry and do not rewrite that status.
In distributed runs this is rank-local telemetry, not a collective failure
protocol; the framework or launcher must propagate the failure and coordinate
recovery across ranks.

`ForeignTrainerAdapter.native_training_session()` wraps one complete native
`train()`/`fit()` call. It catches and re-raises uncaught framework exceptions,
and defers callback `finish()` calls until the native call returns so an exception
during framework teardown cannot leave a successful WeTrain status. The scope
finalizes the adapter on exit; do not reuse it for a later native run. With an
active process group and `distributed_sync=True`, scope exit collectively shares
training outcomes so a reachable rank failure closes every rank that reaches the
boundary. Process loss or a rank stuck inside the framework still relies on the
process-group timeout and launcher.

`wetrain.testing.assert_backend_update_contract()` provides a reusable, optional-
dependency-free test gate for one supported action. Supply four fresh deterministic
run factories: native baseline, adapter observe-only, manually controlled native
reference, and Agent-controlled integration. Each returns
`BackendTrainingEvidence` with final model/optimizer state, trajectory, update
count, and control values consumed by native updates. The caller supplies a
framework-specific equality function that returns a boolean. The helper checks no-op
equivalence, controlled-vs-native equivalence, and that the advertised control
changed and was consumed. It also requires the manual native reference to change
model state, optimizer state, or trajectory relative to baseline; this catches a
control value recorded as consumed by a workload that is insensitive to it.

```python
from wetrain.testing import assert_backend_update_contract

assert_backend_update_contract(
    backend.control_capabilities(),
    action="adjust_learning_rate",
    expected_control=[0.1, 0.02],
    native_baseline=run_native,
    observe_only=run_with_bridge_and_no_agents,
    native_reference=run_native_with_manual_lr_change,
    agent_controlled=run_with_agent_and_governance,
    values_equal=framework_state_equality,
)
```

`examples/framework_neutral_training.py` is a runnable, dependency-free integration
template. It applies update, cooperative-stop, and checkpoint-recovery contracts to
a native Python scalar-SGD loop using an explicit `LearningRateBinding`; run it with
`python -S` to verify the integration does not depend on a framework-specific
WeTrain core path. The update check compares the same four scenarios described
above; stop and recovery each compare native and Agent-controlled loop behavior.

`wetrain.testing.assert_backend_stop_contract()` checks cooperative stop
propagation separately. Return `BackendStopEvidence` from fresh native-reference
and Agent-controlled scenarios, recording the one-based steps where the loop
consumed a stop request. The helper requires the declared `stop_training`
capability, exactly one signal at `expected_stop_step`, exactly that many native
updates, and equivalent model/optimizer/trajectory evidence. This tests that the
framework loop honors `should_stop`; native checkpoint and sidecar recovery still
require framework-specific tests. The helper is exercised by the small PyTorch
Foreign Bridge loop, real CPU Hugging Face Trainer and two-rank CPU Gloo DDP runs,
real Ultralytics YOLO CPU/CUDA runs, and PyTorch Lightning CPU/CUDA runs; each
framework compares an Agent stop request against its native stop reference. The
scalar-SGD example also checks `should_stop` propagation against its own patience
policy, without claiming behavior for another framework.

```python
from wetrain.testing import BackendStopEvidence, assert_backend_stop_contract

assert_backend_stop_contract(
    backend.control_capabilities(),
    expected_stop_step=3,
    native_reference=run_native_until_stop,
    agent_controlled=run_with_agent_and_propagated_should_stop,
    values_equal=framework_state_equality,
)
```

`wetrain.testing.assert_backend_recovery_contract()` checks joint recovery for a
framework-owned native checkpoint and matching WeTrain sidecar. The uninterrupted
and interrupted/resumed scenarios return `BackendRecoveryEvidence` with full-run
model/optimizer/trajectory/control evidence plus Agent and governance state
snapshots. The resumed scenario must report the exact resume step and confirm both
checkpoint loads; report those flags only after inspecting the framework and
WeTrain restore results. Native checkpoint formats and loaders remain
framework-specific. The helper is exercised by real PyTorch Foreign Bridge,
Hugging Face Trainer CPU, and PyTorch Lightning CPU/CUDA resume comparisons. The
dependency-free scalar-SGD example also exercises the same checkpoint/sidecar
protocol with a JSON native-state checkpoint; this validates the shared restore
interface, not a framework-specific checkpoint implementation. A separate real
Ultralytics YOLO CPU regression restores its native checkpoint
with the matching sidecar and compares against a manual native-LR resume from
that same checkpoint; it does not infer uninterrupted-run model equivalence from
YOLO's native EMA checkpoint semantics.

```python
from wetrain.testing import BackendRecoveryEvidence, assert_backend_recovery_contract

assert_backend_recovery_contract(
    backend.control_capabilities(),
    resumed_from_step=2,
    final_step=4,
    uninterrupted=run_from_initial_state,
    interrupted_resumed=run_native_and_wetrain_resume,
    values_equal=framework_state_equality,
)
```

Managed Torch also declares a live profile. It rejects KL/entropy/data-weight
actions without a bound loss or dataset writer, and advertises scheduler or model
structure changes only when their concrete prerequisites are present.
`adjust_max_grad_norm` writes a threshold consumed by the next optimizer update;
it is currently limited to single-process, non-sharded Managed Torch runs.

`LearningRateBinding(read, write, target="external.learning_rate")` connects
framework-owned LR storage without requiring `optimizer.param_groups`. Pass it
as `Experiment.foreign_adapter(learning_rate_binding=binding)` or directly to
`ForeignTrainerAdapter`. It is mutually exclusive with `optimizer`. The callback
must change the value used by the next native training step; the binding does
not own model updates, scheduler ordering, optimizer state or checkpoints.

`NativeControlBinding(action, read, write, target)` provides explicit
read/write/readback for scalar non-LR actions: max gradient norm, KL or entropy
coefficient, scheduler gamma, curriculum scale and hard-sample weight. Pass a
map keyed by canonical action to `Experiment.foreign_adapter` or
`ForeignTrainerAdapter.control_bindings`; the declared target appears in the
capability profile. The external loop must consume the value at its native
update boundary. Failed or mismatched readback stops the foreign run before
checkpoint publication. LR keeps its specialized binding to preserve optimizer
parameter-group semantics.

`NativeActionBinding(action, read, write, normalize, target, binding_id,
write_point)` supports framework-specific JSON-object controls outside the
built-in action set. `normalize` must be deterministic and idempotent, and
`read`/`write` must address the live native value. A custom action is advertised
only when its `InterventionPolicy` includes a positive finite `max_calls`
budget. The binding verifies normalized readback and stores its value plus
`binding_id` in the WeTrain sidecar; after native restore,
`restore_native_controls()` reapplies the value only when the registered binding
identity matches. Native action bindings cannot be included in `RollbackPolicy`
until they provide a compensation contract. Agents call
`mutations.apply_native_action(decision.payload)` from the matching action's
`apply()` method; the facade rejects payloads that differ from the approved
decision.

`DataWeightsBinding(read, write, target="external.data_weights")` provides
read/write/readback for the structured `adjust_data_weights` action. Values are
normalized by name and sum, then the complete normalized mapping is written to
the live native sampler or dataset control and read back before WeTrain records
success. Consumption follows the framework's batch materialization and prefetch
boundary.
Register it in `control_bindings` using the canonical action key. The external
framework remains responsible for consuming the new weights in a subsequent update;
the binding never changes sampling or loss behavior itself. Governed weights are
reapplied by `restore_native_controls()` after native checkpoint restoration.
`build_hf_trainer_callback` accepts the same `control_bindings` argument. HF
users must connect it to a custom sampler that consumes named weights; stock
`Trainer` has no built-in data-source weighting contract. The same argument is
forwarded by LLaMA-Factory, Unsloth, MS-Swift, YOLO and Keras callback builders,
the MS-Swift callback class/registry helpers, and the PyTorch/Optax loop adapter
constructors. These convenience builders also expose `apply_learning_rate`,
defaulting to `True`; setting it to `False` disables only LR writes, while other
bound non-LR controls remain available under their own capability and policy
checks. With Transformers 5.19.0 / Accelerate 1.15.0, `DataLoaderShard`
prefetches one batch, so a callback write can take effect after that cached
batch. Verify the actual sampled source sequence for the installed framework
version.

Native LR writes require finite non-negative values and matching readback
(`rel_tol=1e-6`, no absolute tolerance). Failure aborts checkpoint publication and
latches foreign recovery, as other external write failures do. `verification`
distinguishes `readback` (a binding or optimizer), `declared` (write-only hooks or
trainer arguments) and `cooperative` (caller honoring `should_stop`). Readback
verifies the declared value or mapping; it does not prove that arbitrary framework
code consumes it during training.

After the framework restores its native checkpoint, call
`ForeignTrainerAdapter.restore_checkpoint(step=...)` to load the sidecar at that
exact step. Once the native optimizer, scalar or data-weight bindings, trainer
arguments, and write-back hooks are attached, call `restore_native_controls()`
before the next update. It reapplies every governed native control recorded in
the sidecar, including LR and bound scalar or data-weight controls, and fails
closed if a target is missing or its readback disagrees.
`restore_native_learning_rate()` remains as a
compatibility alias. The adapter refuses further reports or sidecar publication
until native control replay succeeds. Built-in HF, YOLO, and Lightning callbacks
run replay after their native targets are available; the Keras 3 callback does so
when its compiled model is attached.

`ForeignTrainerAdapter.report_evaluation(metrics, *, step, epoch=None, ...)`
records sparse evaluation metrics at the current native update boundary. `step`
must equal the current bridge step, and the mapping must include the active goal
metric. Evaluation does not advance the step or publish a checkpoint. Approved
mutations still write through the normal governance path before the framework's
next training update. Use this for validation metrics such as `val_loss` that
arrive less often than training batches.
When distributed synchronization is enabled, validation runs in the shared
preflight so an invalid evaluation on one rank stops all reachable ranks before
later control phases; with `distributed_sync=False`, the framework owns that
coordination. Distributed reports also require an identical scalar metrics
mapping on every rank by default. `ForeignTrainerAdapter`,
`Experiment.foreign_adapter()`, and `build_hf_trainer_callback()` accept
`distributed_metric_reducer=` plus a stable `distributed_metric_reducer_id=`
for rank-local values. The pure reducer receives normalized scalar mappings in
rank order and must return the same global mapping on every rank; it must not
perform collectives. The LLaMA-Factory, Unsloth, and MS-Swift callback builders,
`build_yolo_adapter()`, and `PyTorchLoopAdapter` forward the same configuration;
Lightning receives it through its configured `ForeignTrainerAdapter`. Keras
currently requires a single-worker strategy. This keeps framework-specific
sample/token/mask weighting outside WeTrain.

For a non-Torch process group, implement the public `ForeignCollective` protocol
(`rank`, `world_size`, `all_gather_object(value)`, and
`broadcast_object(value, src=0)`) and pass it as
`Experiment.foreign_adapter(distributed_collective=...)` or directly to
`ForeignTrainerAdapter`. It takes precedence over Torch auto-detection and
synchronizes only WeTrain control objects; model/gradient collectives and native
checkpoint handling remain owned by the training framework.

The shared Hugging Face callback used by Transformers, TRL, Unsloth,
LLaMA-Factory and MS-Swift routes `eval_*` values through this evaluation path.
Use the exact prefixed name in the Goal (for example, `eval_loss`). The callback
deduplicates HF's matching `on_log` / `on_evaluate` notifications and aligns
`global_step` before scheduled saves without emitting a Bridge event at every
optimizer update.

Foreign actions without a native target no longer report graph-only writes as
native success. Non-LR writes require an explicit allowlist entry or a registered
binding/hook that opts the action in, plus a supported native target. Arbitrary
action names or optimizer/model replacement are not enabled simply by registering a hook. Framework checkpoint
restore is not authorized through a WeTrain sidecar. `finish()` permits terminal
reporting but disables new native writes, which cannot be synchronized by a
subsequent training step.

### InterventionPolicy guardrails

`InterventionRule` budgets and cooldowns must be non-negative integers;
`NumericLimit` accepts only finite non-boolean numeric bounds with `min_value <= max_value`
and a non-negative `max_relative_change`. Policies remain mutable for staged
configuration, so `review()` revalidates their rules before authorizing an action.
`InterventionPolicy.merge(other)` combines different actions and intersects
shared rules: it uses the lower call budget, longer cooldown, tighter numeric
bounds, and smaller relative-change limit. Disjoint numeric ranges raise
`ValueError`; merging never silently replaces a stricter rule with a looser one.

Agent-initiated `restore_checkpoint` is a training mutation and therefore also
requires an explicit rule. Use
`InterventionPolicy.restore_checkpoint(max_calls=...)` for that rule alone, or
compose it with another policy without weakening existing guardrails:

```python
policy = InterventionPolicy.learning_rate(max_calls=8).with_restore_checkpoint(max_calls=2)
```

`with_restore_checkpoint()` returns a merged policy; it never widens the LR
budget, cooldown, or numeric bounds. Configuring `.rollback(...)` authorizes the
runtime's configured automatic rollback watch, but it does not implicitly grant
agents permission to restore arbitrary checkpoints.

### `AgentDecision`

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass(slots=True)
class AgentDecision:
    action: str
    reason: str
    payload: dict[str, Any] = field(default_factory=dict)
    execution_path: tuple[int, ...] = ()
```

`action` and `reason` must be non-empty strings; `payload` must be a mapping and
is normalized to a plain dict. The mutable decision is revalidated when it enters
coordination, review and composite expansion so post-construction changes cannot
bypass the contract. `execution_path` contains child indices through nested
`CompositeAgent` instances. Composites populate it automatically; ordinary
agents leave it empty. Approval requests, decision broadcasts and merged LR
proposals preserve this routing data. JSON arrays are normalized to tuples when
constructing `AgentDecision`; indices must be non-negative integers. Pass the
returned decision to `apply`, including its path. Reconstructing a composite
decision from only action/reason/payload is no longer supported and fails
explicitly.

`CompositeAgent.children` is a read-only tuple. Its topology stays fixed for the
agent's lifetime so delayed decisions cannot switch executors after another
`decide` call. Use a new composite for a new topology, after resolving or rejecting
its pending reviews. Keep root agent names unique and the same configuration on
all distributed ranks. Pending reviews are in-process state, not a cross-version
or cross-process durable command queue. The path is routing metadata, not an
authorization token or a sandbox for arbitrary Python agents.

`ChainedAgent.children` is also fixed. Its returned `chained` decision contains
the complete child command snapshots, including paths, in `payload.decisions`.
The orchestrator expands these snapshots before review and execution. Each leaf
has its own approval, policy check, accounting and action event; configured
rollback policies track eligible leaves individually.
Adding `chained` to a supervisor's auto-approve set does not approve its children.
Direct `ChainedAgent.apply` accepts a routed leaf only; passing an opaque batch
now fails explicitly. Legacy batches containing only `child_count` are rejected.

For embedded callers, `AgentOrchestrator.apply_agent_decisions(...)` returns the
list of successfully applied leaves. `apply_agent_decision(...)` returns whether
at least one leaf succeeded; that boolean does not promise an atomic batch.
Rejected or pending leaves do not undo earlier successes. Reversible failures
restore only the failing child's control snapshot; a new terminal transition
cancels remaining leaves and emits `agent_chain_cancelled`. Terminal report and
memory chains remain usable. Distributed broadcasts contain successful leaves
only. The chain remains an ordered group during conflict arbitration; it is not
a new all-or-nothing transaction or per-child cross-agent arbitration scheme.

### `TrainingState`

Holds the full mutable state of a training run: metrics, optimization params, runtime diagnostics, and history.

```python
from wetrain import TrainingState

state = TrainingState()
state.metrics["loss"] = 0.5
state.optimization["lr"] = 0.001
state.record_history(step=1)
```

For a framework-specific `NativeActionBinding`, Agents can inspect its last
observed value through `state.native_action_control(action)`. It returns a
detached `{"binding_id": ..., "value": {...}}` object, or `None` before that
action has been observed. Agents do not need to read the adapter's raw
diagnostics structure, and edits to the returned object cannot change runtime
state.

Unqualified queries and newly recorded history aliases use the same precedence:
`metrics > optimization > representation > runtime > data > diagnostics`, then
top-level scalar fields (`learning_rate`, `best_metric`, `goal_progress`). Every
enabled layer also retains its own qualified series, such as `metrics.loss` and
`optimization.loss`. Diagnostics history requires opting in through
`StateHistoryConfig.layers`; it is excluded by default.

Filtering history does not change field resolution. If the first layer containing
a name is excluded, or its value is nonnumeric, no unqualified sample is recorded
for that observation; a lower layer or scalar cannot substitute for it. Qualified
history remains available for enabled numeric fields. `metric_history(name)`
resolves the same source-aware series for built-in strategies and callers that
need raw points. Qualified names always select that exact series. Aggregated
history queries use this resolver too. If an old unqualified alias conflicts with
qualified histories from another layer, the unqualified query returns `None`
instead of guessing; callers can query a trusted qualified series directly.
Historical snapshots with no current field can still use the first available
qualified series.

An alias samples the result of field resolution at each observation. If fields
appear or disappear, its source can change; use a qualified history name when
source identity must stay fixed. History queries aggregate recorded samples, so
their last value can predate a missing/nonrecorded current observation. Re-recording
a numeric field at the same step replaces that step's sample, including scalars.

Existing histories, including restored checkpoints, are preserved without guessing
past provenance. Old aliases affected by cross-layer collisions are not automatically
rewritten. Built-in metric-driven strategies use source-aware history and decline
ambiguous legacy series; use a known qualified series for analysis, or explicitly
start a new history window if the old provenance cannot be established.

### `Graph`, `GraphNode`, `GraphEdge`

```python
from wetrain import Graph, GraphNode, GraphEdge

g = Graph()
g.add_node(GraphNode(name="model", kind="model"))
g.add_edge(GraphEdge(source="dataset", target="model"))
order = g.topological_order()
copy = g.clone()
```

`Graph.clone()` deep-copies node configs and full edge records (source, target,
type, weight and metadata), preserving internal shared references while isolating
the copy from the original. It rebuilds adjacency indexes from the copied edges,
so dependency/impact queries and topological ordering use the same topology.
Parallel edges, cycles and self-loops are preserved; cloning does not require a
DAG or make a cyclic graph topologically sortable.

Async Agent submissions, rollback snapshots/restores and mutation compensation
snapshots use this same in-memory copy contract. Metadata must support Python
`deepcopy`; copy failures reject snapshot creation before mutation. Agent execution
reports failed rollback-snapshot creation as a snapshot error without spending
the intervention budget. Rollback prepares copied nodes and edges before publishing
restored control state, preserving the live Graph object's identity.

This is an in-memory control-graph copy, not a native model/optimizer checkpoint.
`Graph.snapshot()` remains the compact node/adjacency view. Runtime checkpoints
add `graph_state.schema_version=1` with the ordered full edge records, and validate
it against the compact adjacency before loading native weights. Legacy checkpoints
without `graph_state` remain readable; their edges retain topology with historical
defaults (`feeds`, weight `1.0`, empty metadata) until the next save. Unknown graph
state schemas or mismatched topology are rejected before publishing restored state.
Foreign distributed control payloads carry the same versioned edge records. Edge
metadata in a checkpoint must be JSON-serializable; save fails before publishing
the checkpoint if it cannot be encoded.
Custom deepcopy implementations remain responsible for their own copy semantics;
this API is not an untrusted-code sandbox.

### Observation timelines and stale decisions

Each `TrainingState` has a process-local `timeline_id`. Copies used for observation
preserve it; fresh states receive a new ID. Checkpoint recovery and automatic
rollback advance the live ID after preflight, before a native restore attempt or
control-state publication. A partially failed native restore also invalidates prior
observations. Control compensation cannot restore an old ID. IDs are not part of
`TrainingState.to_dict()` and are never loaded as authority from checkpoint JSON.

Bridge reports with an explicit step lower than the current step also advance the
timeline, including error reports. Custom backends that rewind outside these paths
must call `state.advance_timeline()`; ordinary monotonic step progression does not
change identity.

Async tasks and `AsyncAgentOutcome` carry the original `timeline_id` alongside
`observed_step`. Outcomes with missing/mismatched IDs or a future observed step are
rejected, even when `AsyncAgentConfig.max_staleness=None`. That setting disables
only the age limit within one timeline. Stale errors are discarded before being
reported as current Agent failures. Dropped observations emit `agent_decision_stale`
with a reason, both IDs, observed/current steps and the age budget; diagnostics
also increments `stale_decisions`.

Provenance is checked at collection, after the Agent lock is acquired, before each
expanded command, and after review before execution. Synchronous coordinated
batches and the distributed primary's approval pass bind the same observation
provenance; a restore cancels subsequent commands from the old batch. Replicas
receive only successfully applied leaves. Process-local IDs are not a distributed
consensus or native checkpoint generation protocol.

Custom producers of `AsyncAgentOutcome` must set the ID captured at observation;
do not substitute the current ID when delivering an old result. Custom coordination
strategies must preserve `RuntimeAgentIntent.timeline_id` and `observed_step`.
Built-in LR merging preserves the shared ID and uses the oldest contributing step;
missing provenance on a selected async intent is rejected.

`CoordinationStrategy.resolve()` is an arbitration hook, so it must treat the
submitted intents as read-only. Custom strategies receive detached intent
copies; candidate mutations are rejected, and returned candidate references are
mapped back to their original intent identity. To merge proposals, return a new
`RuntimeAgentIntent` with an owner and resource from the candidate set, aligned
action/decision/payload fields, and explicit accounting for every input as
selected, deferred, or conflict-blocked. Custom strategy inputs must have
copyable intent data so the runtime can isolate them from source proposals.
For a parent/child overlap, `resolve()` receives the common parent resource as
its `resource` argument while each intent keeps its original resource path.
Sibling paths are not sent to this extra arbitration pass, and a custom result
may select at most one intent for each overlapping pair.

Managed checkpoint publication is deferred while async Agent tasks or unapplied
outcomes remain. The previous consistent checkpoint stays authoritative, and a
`checkpoint_skipped` event records the step. Managed distributed Torch ranks
coordinate readiness and skip together. The final checkpoint is written after the
worker drains when shutdown configuration allows it.

`ReviewRequest` and REST review responses include `timeline_id` and `observed_step`.
They also expose `contributing_agents`; merged LR reviews list every source Agent
while `agent_name` identifies the representative Agent whose `apply()` executes
the merged command. The supervisor also assigns an opaque, supervisor-local
`agent_ref` to the exact runtime instance. Approval follows this reference even
when multiple Agents share a display name, and applied/resolved events retain it
for attribution. Legacy requests without a reference can resolve by name only
when that name is unique; ambiguous requests return HTTP 409 and remain pending.
Decision and provenance fields are read-only after creation; reading `payload`
returns a detached deep copy. The pending and expired review queues are exposed
as read-only mappings, and only the supervisor changes request status. Applied
events retain the contributor list, including on distributed replicas.
The REST approval route checks these again; a stale request returns HTTP 409 and
remains pending for explicit rejection. Custom approval callers should forward both
as `observed_timeline_id=` and `observed_step=` to `apply_agent_decision`. A direct
call without provenance denotes a fresh command on the current timeline, including
legacy manually created review requests. Each child of that command still belongs
to the timeline where expansion began.

`POST /experiments` accepts an optional `supervisor` object. Omitting it preserves
the no-supervisor behavior. When present, `auto_approve` selects actions that do
not wait for a person; an empty list requires approval for every action. If the
field is omitted, the `HumanSupervisor` defaults remain in effect (learning-rate
adjustment, report recording and memory persistence are auto-approved).
Configured action names and incoming decisions/proposals are canonicalized
before approval matching, so legacy aliases receive the same policy.
`review_timeout_seconds` optionally sets a positive finite deadline for pending
requests; `null` leaves them pending until explicitly resolved.

The REST API accepts the built-in `AdaptiveLRAgent`, `FrozenLRAgent`, `WarmupLRAgent`,
`GradientHealthAgent`, `EarlyStoppingAgent`, `MemoryAgent`, `ReportAgent`, and
`LLMAdvisorAgent` types. Unsupported agent types and fields return HTTP 422
instead of being silently ignored; reusing an active experiment name returns
HTTP 409 rather than replacing the existing run. The LLM advisor accepts cadence, numeric
bounds, retry, token-budget, and cooldown options; its provider is configured
in the server process with `WETRAIN_LLM_*` environment variables. Credentials
and client endpoints are not accepted in request JSON, and advice still passes
the experiment's `InterventionPolicy` before a mutation is applied.

Trusted server-side code can register an additional Agent factory before serving
requests. A factory receives the declared JSON options and a copy of the
experiment `Goal`, and must return an object implementing `observe`, `decide`,
and `apply`. Only declared fields are accepted. `GET /agent-types` lists the
built-in and registered names and fields. Registration does not import code named
by a client or execute Python from a request; registered code runs in-process
with the same trust level as the server.

```python
from wetrain.server import register_agent_factory

register_agent_factory(
    "my_project.validation_agent",
    lambda options, goal: ValidationAgent(
        metric=goal.primary_metric, direction=goal.direction, **options
    ),
    fields={"patience", "min_delta"},
)
```

REST experiments can select a built-in same-step coordination strategy when
they attach multiple Agents. `priority_wins` is the default;
`merge_same_action` combines compatible LR proposals before arbitration;
`defer_low_priority` applies only the highest-priority intent when it meets
`min_priority` (default `0.5`, a finite value in `[0, 1]`), otherwise it defers
every intent for that resource. Deferrals include the configured threshold and
observed priority in the runtime diagnostics and event log. The obsolete
`defer_ratio` option is rejected. The request cannot supply a strategy class or
Python code. A thresholded configuration looks like
`{"strategy": "defer_low_priority", "min_priority": 0.8}`.

```json
{
  "experiment_name": "reviewed-run",
  "goal": {"primary_metric": "loss", "max_steps": 100},
  "agents": [{"type": "AdaptiveLRAgent", "patience": 3}],
  "coordination": {"strategy": "merge_same_action"},
  "supervisor": {
    "auto_approve": [],
    "review_timeout_seconds": 900
  }
}
```

Review responses include `expires_at` (Unix time in seconds) or `null`. Listing
reviews removes expired requests and emits `review_expired`. Approving an expired
request returns HTTP 410 and does not execute its mutation. Existing stale-timeline
and current intervention-policy checks still run for live requests.

Synchronous Agent and Bridge operations run in a worker thread and share a
per-experiment lock. Slow provider calls do not block the server event loop;
state changes and snapshots for one experiment remain serialized, while health
checks and unrelated experiments remain responsive.

Running Python Agent code is not forcibly cancelled. Old queued/running work may
finish, but its outcomes cannot mutate the restored timeline. Managed checkpoints
also persist stateful Agents that implement the Agent checkpoint hooks; this does
not restore native RNG/data cursors or solve the separate native recovery-failure
latch contract. See [Agent checkpoint state](#baseagent).

### Recovery-required mutation gate

When a native weight loader fails, WeTrain latches the error outside mutable
`TrainingState.diagnostics`, sets status to `failed`, and preserves the original
exception. Clearing diagnostics or changing status through a retained state
reference cannot unlock native writes. The same private latch protects uncertain
mutation effects when compensation fails.

Optimizer, scheduler, model/adapter, data-weight and coefficient writes check the
gate at the MutationHandler before touching the backend. Runtime, the public
`TrainingLoop` entrypoint, Bridge and checkpoint save also refuse further
training/publishing while recovery is required.
Same-batch commands are cancelled after failure. Reporting may remain available,
but calling a training mutation from a reporting Agent is rejected at the actual
mutation boundary. A control-only snapshot cannot clear a native-loader failure.

Recovery attempts pass through `restore_checkpoint` capability, human review and
intervention budget when an Agent initiates them. A retry may load native weights
and optimizer state; only after all native loading and control-state publication
succeed does WeTrain clear the recovery latch and error diagnostics. An earlier
partial load followed by another failed retry remains latched. With no native
backend, an explicitly validated control checkpoint can clear a control-only
compensation latch. External integrations remain responsible for their native
state restore protocol and must keep the Bridge recovery gate closed until it
completes.

### `OptaxLoopAdapter` and `optax_learning_rate_binding`

Import `OptaxLoopAdapter` from `wetrain.integrations`; `JaxDistributedCollective`
is also exported from `wetrain`. The adapter signature is
`OptaxLoopAdapter(bridge, *, get_optimizer_state, set_optimizer_state,
apply_learning_rate=True, control_bindings=None, distributed_collective=None)`.
It exposes a `jax-optax` capability profile and reuses `report_step(...)` /
`finish()`. Single-process JAX needs no collective. Multi-process JAX requires
an explicitly injected `JaxDistributedCollective` (or a conforming
`ForeignCollective`) whose rank and world size match the initialized JAX process
group. Callbacks must read and replace the live optimizer state consumed by the
next native step. Configure the experiment's optimizer metadata, goal and
`InterventionPolicy` before allowing Agent LR changes.

`optax_learning_rate_binding(get_optimizer_state, set_optimizer_state)` returns a
`LearningRateBinding` targeting `optax.hyperparams.learning_rate`. It validates
an outer injected state and replaces only its LR entry, retaining other native
state. LR must be an unscheduled float32/float64 scalar with one addressable
scalar shard per process; scheduled LR, vector LR and multiple local LR shards
are rejected. A globally replicated scalar is supported when the distributed
adapter confirms rank values agree. Importing either API does not import
optional ML dependencies.

See the [JAX/Optax recipe](integration-guide.md#jax--optax-framework-owned-jit-loop)
for state handoff, limitations and real CPU/JIT verification. The JAX collective
synchronizes WeTrain control objects only; JAX owns array sharding, gradients,
optimizer execution and native checkpoints. This does not provide native
rollback or establish multi-host networking/GPU production readiness.

### `build_keras_callback` and `keras_learning_rate_binding`

Import from `wetrain.integrations` or `wetrain`. The optional Keras 3
`build_keras_callback(bridge, *, apply_learning_rate=True)` returns a native
`keras.callbacks.Callback`. Keras owns `Model.fit()`, optimizer updates and
native checkpoints; the callback reports each completed optimizer update,
applies only a governed scalar LR through readback, and sets
`model.stop_training` when WeTrain requests a stop. It also accepts
`work_unit_extractor=None` to attach an explicit `WorkUnit` to each observed
training update. It requires
`steps_per_execution=1` and rejects known multi-replica strategies. A scheduled
LR can be observed when `apply_learning_rate=False`, but cannot be written back.

`keras_learning_rate_binding(optimizer)` creates a
`LearningRateBinding` for a finite, non-negative, scalar, assignable Keras
optimizer LR. Importing WeTrain does not import Keras; building the native
callback requires Keras 3 and a selected Keras backend. Sidecars are not
published automatically: call `callback.adapter.publish_checkpoint(step=...)`
after the matching native framework save. On resume, Keras must restore its
native checkpoint first; the callback then restores the sidecar at the exact
optimizer iteration and reapplies governed LR before training continues.

See the [Keras 3 integration recipe](integration-guide.md#keras-3) for setup,
simulated and real CPU verification, and coverage limits.

### Foreign callback work-unit extraction

HF-compatible (`build_hf_trainer_callback`, LLaMA-Factory, Unsloth and
MS-Swift), Lightning, Keras and YOLO callbacks accept an optional
`work_unit_extractor`. It receives a `ForeignStepContext` with `framework`,
`phase`, `step`, `epoch`, scalar `metrics`, and a `native_event` mapping, then
returns `WorkUnit(count, name, scope=...)` or `None`. An
omitted scope remains valid for single-process runs; distributed runs require an
explicit scope so equal-sized local batches cannot be mistaken for a global
count. `scope="global"` says every rank already knows the complete count;
`scope="rank_local"` says the adapter should sum each rank's contribution.
Global counts must be positive; local counts may be zero on one rank, but their
aggregate must be positive. Only training observations invoke the
extractor; evaluation observations and duplicate reports for the same native
step do not add work units. The callback never guesses sample or token counts.
An extractor exception or invalid `WorkUnit` fails the observation before it
can be checkpointed; distributed callbacks relay the error through the adapter's
collective observe phase so participating ranks stop together.

`native_event` preserves the framework's callback objects: HF-compatible
callbacks provide `args`, `state`, `control`, `logs` and `kwargs`; Lightning
provides `trainer`, `pl_module`, `outputs`, `batch` and `batch_idx`; Keras
provides `batch`, `logs` and `model`; YOLO provides `trainer` and `boundary`.
These raw values are framework-specific. The returned count must match the work
represented by that observation after preprocessing, accumulation and
prefetching. HF's callback frequency is capped by `TrainingArguments` logging
cadence; when every update needs its own count and timing sample, configure HF to
log every step and set `log_every=1`. `log_every > 1` only adds callback-side
filtering. In distributed runs, use the same scope and unit name on every rank;
the adapter validates equal global counts or sums rank-local counts, and fails
closed on partial or inconsistent declarations. Work-unit evidence requires
`distributed_sync=True`. Incorrect counts can still make harness comparisons
misleading, so the caller remains responsible for validating the input pipeline's
actual work.

```python
from wetrain import WorkUnit, build_hf_trainer_callback

def declared_work(context):
    # Compute this from the exact training input represented by the observation.
    count = count_preprocessed_tokens(context.native_event)
    return WorkUnit(count=count, name="tokens", scope="rank_local")

callback = build_hf_trainer_callback(bridge, work_unit_extractor=declared_work)
```

### `ReducingLossStrategy`

Optional extension of `LossStrategy`, exported from `wetrain` and
`wetrain.loss_strategy`. Implement both `per_sample_loss(loss_fn, predictions,
targets) -> Tensor` and `reduce_loss(loss_fn, predictions, targets, losses,
sample_weights) -> scalar Tensor`. `losses` retains the strategy's original
shape, and `sample_weights` is a detached batch vector. The scalar must preserve
the autograd path for training. Auxiliary losses are added after this reduction.

`DefaultLossStrategy` implements this contract for native CE/NLL effective means,
soft-label CE, element means/sums and KL batchmean. Sample weights affect only
the numerator. Strategies without a reducer retain historical per-example mean
semantics. See the [Managed loss contract](integration-guide.md#managed-torch-loss-reduction-and-sample-weighting)
for normalization, compatibility changes and undefined-denominator handling.


### `AgentSandbox` and `Experiment.run_sandbox`

`Experiment.run_sandbox(states, *, clone_factories=None)` returns a
`SandboxResult`. `AgentSandbox(..., clone_factories=None).run(states)` also
accepts `TrainingState` objects. Each invocation creates an independent session:
Agent instance fields (including composite children), supervisor queues/counters,
policy, goal, graph and nested inputs are copied together, preserving internal
aliases. Planning runs on these copies and leaves the experiment's `plan_bundle`
untouched. Decision payloads are captured per action; `apply` is never called.
Preview intervention budgets start fresh on each invocation. Approval request IDs
belong to that preview, not the live supervisor queue.

The default copier handles standard data containers and supported WeTrain state
records without invoking user-defined constructors, pickle or `__deepcopy__`. Unsupported input
objects, including SDK clients, locks, tensors and callback functions, raise the
public `SandboxCloneError` before planning/observation/decision/review hooks.
For custom resources, `clone_factories` maps an **exact type** to a callable
`factory(live_object) -> independent_preview_object`. It must return a fresh,
compatible instance on every invocation, preserve the desired starting state,
and neither mutate nor retain mutable references to the live object. Factories
are responsible for native resources, closures and shared storage; the checker
only detects shared Python instance/container identities. Prefer an offline
client or deterministic fixture for LLM previews. Factory exceptions are wrapped
in `SandboxCloneError` with the original cause; Agent factories must return a
`BaseAgent`. Mutable class containers require an explicit Agent factory.

This is a preview of `plan → observe → decide → review`, not a full Runtime
simulation: it does not execute mutations, recompute losses, replay current-step
shared-bus publication, feed outcomes back or inherit the live runtime budget.
Python methods/classes remain shared. Globals, custom factory side effects,
I/O, RNG, closures and native-resource aliases are outside the isolation contract.
Use only trusted code; this API is not a process or security sandbox.


### Research trial metric and selection contract

`coerce_run_result` and `foreign_trial_runner` resolve a mapping's objective in
this order: explicit `metric`, top-level `primary_metric` key, then
`metrics[primary_metric]`. Presence takes precedence over validity: an explicit
null or invalid higher-priority value does not fall back to another field.
No different metric (including `loss`) is substituted. A foreign launcher scalar
or an explicit `metric` declares the value of the requested primary metric; the
launcher is responsible for computing that signal correctly.

Selection accepts finite Python `int`/`float` values, excluding booleans, strings,
NaN, infinity and integers too large for a float. Framework tensors should be
converted to a scalar explicitly by the launcher. Missing/invalid observations
remain in `report.runs`; they are not converted to zero or marked as failed jobs.

Eligible statuses are `completed`, `goal_reached`, `max_steps_reached` and
`stopped` (a normal policy stop with a valid metric). Failed/error, running,
initialized, cancelled, operator-stopped and unknown statuses are ineligible.
External launchers must map their native lifecycle to this contract; an omitted
mapping status defaults to `completed` because the launcher is synchronous.

The same eligibility rule drives `best_run`, next-round `context.best_run`,
target stopping, convergence, finding evidence and the report's memory graph.
`report.to_dict()["selection_exclusions"]` lists proposal ID, label, original
status and rejection reason. All attempts remain visible in `completed_runs` for
proposal generators, including unsuccessful attempts. `report.passed` means at
least one eligible candidate exists; `summary.target_reached` separately reports
the target result. No eligible candidate means no winner, no selected memory edge
and no target success.

`selection_metric="best_metric"` and metadata selectors remain explicit alternate
ranking modes; they apply the same status/finite-value checks to the selected
field. They do not require a valid final `metric`. Callers remain responsible for
using consistent meaning, units and direction across trials. Converting a
`SearchResult` to a research report requires `search.metric == question.primary_metric`;
a different metric cannot be relabeled during conversion. This does not change
the standalone `SearchResult.best` or harness benchmark selection algorithms.


### Workload soak goals

`run_workload_bridge_soak(experiment, step_fn, config=None)` preserves
`experiment.goal_config.primary_metric`, `direction` and `target` exactly.
`target=None` disables target-based early stopping, including for accuracy,
reward and loss. Zero is an explicit target and remains valid. Configure any
workload threshold through `experiment.goal(...)`; `SoakTestConfig.target_loss`
only defines the synthetic loss workload's goal.

The soak config still sets the step budget, run name, artifacts and retention
settings on the supplied experiment. Without a config, the existing experiment
name and max_steps are used. This API does not isolate or reset Agent state or
provide native checkpoint/data-cursor replay.

`SoakTestReport.goal` and its JSON `goal` field record the effective metric,
direction, target, max_steps and steps_per_epoch. A reported `goal_reached`
status only counts as successful when the finite final metric meets a finite
explicit target. The `primary_metric_present` check now requires a finite numeric
value; bool/string/NaN/infinity are invalid. Nonfinite arithmetic cannot count as
improvement. Existing operational checks still apply.

`passed` requires completion of the requested steps or a verified early goal,
a finite final metric, improvement or a verified target, and all retention,
artifact, memory, checkpoint, Agent and readiness checks. Completing a constant
metric run without a target does not prove improvement. The CLI
`readiness workload --json` includes the same goal and checks and retains exit
code 0 for pass, 2 for a failed report. These checks do not prove long-duration
stability when a goal ends the run early, validate every historical observation,
or establish cross-seed Agent benefit.


### Paired Agent effectiveness checks

`run_adaptive_lr_effectiveness_check(EffectivenessConfig(...))` evaluates the
synthetic LR-sensitive workload across paired seeds. Each baseline and Agent
trial receives the same seed-specific objective and observation noise and the
same step budget. The default config uses five seeds and requires at least three
valid pairs. Its report includes per-seed metrics, status, consumed steps,
mutation counts and exclusion reasons, plus mean relative improvement, sample
standard deviation and a paired 95% t confidence interval. Failed, incomplete,
unequal-budget and non-finite pairs remain visible but do not enter the
statistics. Passing requires the configured mean-improvement threshold and a
confidence interval above zero; a single valid seed cannot pass the interval
check.

```python
from wetrain import EffectivenessConfig, run_adaptive_lr_effectiveness_check

report = run_adaptive_lr_effectiveness_check(
    EffectivenessConfig(steps=18, seeds=(13, 29, 47, 71, 101), min_valid_seeds=3)
)
print(report.relative_improvement, report.relative_improvement_ci95)
for trial in report.trials:
    print(trial.seed, trial.valid, trial.relative_improvement, trial.exclusion_reason)
```

This is a synthetic harness check. It helps verify paired-budget evaluation and
failure handling; it does not establish model-quality gains, cross-task
comparability or general Agent benefit. Real-workload, multi-seed evaluations
must still control initialization, data order and compute budget in the native
framework.


### Harness benchmark eligibility

`HarnessReporter(profiler, analyzer, run_status=None, training_steps=None,
warmup_steps=0)` includes lifecycle status, training budget, excluded warmup and
rejected samples in its JSON report. Standalone profiling remains descriptive
without a status; comparison requires an explicit successful lifecycle status.
Older reports without status are excluded until the producer supplies that
provenance. CLI profile/benchmark and train-end profiling callbacks pass the
actual runtime status; do not assign `completed` to an unsuccessful run merely
to make it rankable.

`comparison_summary(reports)` ranks only `completed`, `goal_reached`,
`max_steps_reached` or `stopped` runs with a positive integer sample count,
a finite positive mean total latency, no rejected samples and no profiling error.
Failed, incomplete, operator-stopped and unknown runs are excluded even if they
have valid partial timings. Per-step comparisons require matching training-step
budgets, warmup counts, measurement bases, post-warmup sample counts and step
IDs. A mismatch or missing comparison metadata excludes every otherwise
eligible candidate rather than selecting across different budgets or timing
windows.
Original input indices remain stable. Each config includes `status`, `eligible`,
`exclusion_reason`, training/warmup steps, timing sample count (`steps`), optional
config overrides and execution/profiling error context. Missing or invalid
latency is `None`/JSON null, never an inferred zero. Optional absent P95 is also
null and does not prevent mean-based ranking. A genuinely measured zero sample
is retained, but an all-zero mean is not rankable.

`wetrain harness profile` and `wetrain harness benchmark` accept
`--warmup-steps N`, which removes records and rejected timing samples whose
native step is at or before `N`. Profiles default to per-step latency. Producers
may declare a positive finite `work_units` count and a non-empty
`work_unit_name` on every measured step. The work-unit name is retained per step;
missing counts or changing units make that profile ineligible rather than
silently reverting to per-step ranking. Managed Torch reports global sample slots
per step (`work_unit_name="samples"`) and uses that count for sample throughput.
For distributed runs, this is local batch size multiplied by active world size;
it assumes equal batch sizes across ranks, as with the managed default
`DistributedSampler`. A custom uneven sampler needs a separately measured global
count before sample-normalized results are comparable.

When every sample declares a consistent unit, the report includes
`summary.work_units.total_work_units` and
`summary.work_units.mean_latency_ms_per_work_unit`. Multiple work-unit candidates
may use different step budgets and sample counts, but they must use the same
warmup-step count and exact unit name, and must cover equal total measured work.
The winner is ranked by total measured latency divided by total work units. This
allows batch sizes or sequence lengths to vary only when the declared unit
faithfully represents the intended work and total work is matched. The harness
cannot verify data order, workload equivalence, model quality or statistical
significance; callers remain responsible for those conditions.

`StepProfileRecord.from_diagnostics` now requires an explicit finite nonnegative
total from `latency_breakdown.total_ms` or `step_latency_ms`; an invalid explicit
breakdown total does not fall back. Supplied stage durations must also be finite
nonnegative numbers. Missing stage components retain their historical zero
placeholder; they do not establish that a stage actually consumed zero time.
`StepProfiler.record` keeps invalid samples in `rejected_samples` with step/reason
and excludes them from statistics. Any rejected sample makes the profile
ineligible for comparison, avoiding biased selection after dropping bad data.
Bool/string/NaN/infinity are not measurements. Producers should use `record`
rather than directly inserting arbitrary objects into `profiler.records`.
Tracker output includes `harness/valid_sample_count` and
`harness/rejected_sample_count`; CLI and tracking history extraction preserve raw
timing types until this validation.

Comparison's best/worst/speedup and winner recommendations use only eligible
runs. No eligible run means `winner=None`, empty summary/recommendations and CLI
exit code 2; at least one eligible run gives exit 0 even if other configurations
failed. `harness profile` also returns 2 for an unusable profile. JSON and text
benchmark output use the same selection; the table shows N/A and exclusion
reasons. `--output` continues to save individual config/report pairs with status
and errors. Execution/setup errors are recorded per candidate so later configs
can run; a profiling exception preserves a successful training status and records
`profiling_error` instead. A nonrepresentable speedup ratio is null.

This is ranking by observed mean step latency or declared work-unit latency, not
validation of equivalent workloads, data order, model quality, warmup policy,
device synchronization or statistical significance. Callers must establish those
comparison conditions. Timing sample count may reflect retained/sampled history,
not total trained steps.

## Paired validation of a research candidate

`wetrain.confirm_candidate` evaluates a shortlisted policy against a named reference before final testing. Pass policy IDs from your search and a callback accepting `(policy_id, seed)` and returning a finite validation metric. Use fresh seeds, matched training budgets and a held-out validation split. The caller owns training and data separation.

```python
from wetrain import confirm_candidate

decision = confirm_candidate(
    candidate=report.best_run.proposal_id,
    baseline="cosine-0.05",
    direction="max",
    seeds=[313, 317, 331, 337],
    evaluate=train_and_score_on_confirmation_split,
    min_wins=3,
    min_improvement=0.001,
)
selected_policy = decision["selected"]
```

The JSON-compatible result includes per-seed metrics, signed gains, win count, mean gain and the selected ID. Positive gains favor the candidate in either metric direction. By default a strict majority of wins and a positive mean gain are required. `min_improvement` uses the original metric units. Equal IDs skip evaluation, and an invalid score or training error aborts confirmation. The rule expresses a practical promotion threshold. It does not compute a statistical confidence level.

### Confirming a candidate across validation panels

`confirm_candidate_across_panels` retains the incumbent unless the candidate meets the paired win count and minimum mean improvement on **each** named panel. Use it when promotion requires improvement across sites, populations or time periods. For example, score the same fitted model on two validation periods before evaluating the selected policy on a later period.

```python
from wetrain import confirm_candidate_across_panels

decision = confirm_candidate_across_panels(
    candidate="online-0.045",
    baseline="onecycle-0.045",
    direction="max",
    seeds=[9100, 9101, 9102, 9103, 9104, 9105],
    panels=["earlier", "later"],
    evaluate=lambda policy, seed, panel: validation_scores[policy][seed][panel],
    min_wins=4,
    min_improvement=0.001,
)
```

The callback receives a policy ID, a seed and a panel name. Cache fits by policy and seed when panels share a model. The result includes `selected`, `reason` and one complete paired comparison per panel under `panels`. A panel with a tied metric can prevent promotion. The decision expresses a deployment criterion and carries no guarantee for future populations. [Chronological evaluation](experiments/WeTrain_TEMPORAL_DRIFT_2026-11-20.md)

### Classification panel coverage

`classification_panel_score` accepts a declared label set and integer counts keyed by label. It reports the overall accuracy and per-label recall. If any required label has zero samples, `missing_labels` identifies it and `balanced_accuracy` is `None`. With coverage for every target label, balanced accuracy is the unweighted average of the label recalls.

```python
from wetrain import classification_panel_score

score = classification_panel_score(
    required_labels=["empty", "occupied"],
    totals={"empty": 100},
    correct={"empty": 100},
)
assert score["accuracy"] == 1.0
assert score["missing_labels"] == ["occupied"]
assert score["balanced_accuracy"] is None
```

## User-directed ablation studies

Use `AblationStudy` to evaluate the effects of individual changes under a research brief. The question sets the outcome and its optimization direction. `baseline` contains common settings, `conditions` contain the other fixed settings for each comparison, and `factors` list alternatives to individual baseline fields. A condition cannot override a baseline field. Seeds share a control within a condition. Put concrete trainer settings in these fields and declare the total budget with `max_runs`. The plan validates that the complete matched design fits that budget.

```python
from wetrain import AblationPrediction, AblationStudy, ResearchQuestion, render_ablation_markdown

study = AblationStudy(
    question=ResearchQuestion("Does clipping improve validation loss?", primary_metric="loss", direction="min"),
    baseline={"clip": False, "epochs": 12},
    factors={"clip": [True]},
    conditions={"small": {"width": 64}, "wide": {"width": 256}},
    seeds=[10, 11, 12, 13],
    minimum_effect=0.02,
    max_runs=16,
    predictions={
        "wide_model": AblationPrediction(
            premise="If the wide model is limited by large gradients, clipping should lower its loss.",
            when={"width": 256}, factor="clip", value=True, expect="benefit",
        )
    },
)
plan = study.plan()
result = study.run(train_proposal)  # Existing ResearchRunner protocol
markdown = render_ablation_markdown(result)
```

An agent can translate a natural-language brief into the same JSON schema and load it with `AblationStudy.from_dict(request)`. A runner accepts a `ResearchProposal`, uses its complete variant to configure and seed the trainer, and returns the declared score and optional diagnostic metadata. The caller owns training, matched initialization, data splits and scoring. To reanalyze archived evidence, use `study.analyze(list_of_research_run_results)`. Duplicate IDs, unexpected IDs and mismatched configurations are rejected. Missing and failed pairs remain visible and block a directional conclusion.

Each `AblationPrediction` declares a premise, an exact match on condition fields, a changed factor/value and an expected effect (`benefit`, `harm`, or `negligible`). Planning binds this prediction to named comparisons before execution. Gains are oriented to favor improvement. The 95% percentile interval resamples paired seeds 2,000 times with a fixed random seed. Intervals wholly above the positive margin or below its negative imply practical benefit or harm. An interval contained in the tolerance band indicates a small effect under the sampled conditions. One observation or a boundary-crossing interval leaves the relevant claim unresolved. A universal prediction is consistent only if every matched comparison supports it. A comparison that excludes its prediction provides a counterexample. These descriptive intervals are conditional on the scored data and carry no multiplicity adjustment.

```bash
wetrain research ablate --request examples/gas_ablation_request.json
wetrain research ablate --request request.json --runner my_training.py:train_proposal
wetrain research ablate --request examples/gas_feedback_request.json \
  --results docs/audits/ablation_feedback/ablation_reasoning_results.json --markdown
```

Without a runner or archived results, the CLI prints the planned matrix as JSON. `--results` accepts a complete matching report or a JSON array of raw run records. The CLI returns status 2 for incomplete paired evidence. Completed comparisons yielding harm or an unresolved prediction are valid study outcomes. [Two real GPU studies, reports and requests](experiments/WeTrain_ABLATION_REASONING_2026-11-20.md)
