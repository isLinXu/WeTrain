# WeTrain External Framework Integration Guide

This guide explains how to integrate WeTrain with external training frameworks (HuggingFace Transformers, PyTorch Lightning, DeepSpeed, Megatron-LM, etc.).

---

## Table of Contents

- [Protect native training](#protect-native-training)
- [Observe native training](#observe-native-training)
- [Replay a training log before connecting a trainer](#offline-replay)

1. [Integration Overview](#integration-overview)
2. [Using the Bridge API](#using-the-bridge-api)
3. [ArchitectureResolver: Extending Model/Loss Types](#architectureresolver-extending-modelloss-types)
4. [Auxiliary Loss Aggregation](#auxiliary-loss-aggregation)
5. [Distributed Training: DDP, FSDP, NCCL](#distributed-training-ddp-fsdp-nccl)
6. [Gradient Checkpointing Safety](#gradient-checkpointing-safety)
7. [Framework-Specific Recipes](#framework-specific-recipes)

---

## Protect native training

Run `python -m pip install wetrain==0.1.4` in an existing PyTorch environment.
For a fresh environment choose one framework extra from the [CPU comparisons](../README.md#compare-protected-training)
and run the matching v0.1.4 example. Keep using your existing forward pass, backward pass and optimizer.

```python
import wetrain

with wetrain.protect(optimizer, lr_factor=0.5, recovery_steps=2) as guard:
    for batch in loader:
        optimizer.zero_grad()
        loss = compute_loss(model, batch)
        loss.backward()
        optimizer.step()
        if guard.last_committed:
            scheduler.step()  # only for schedules indexed by successful updates
print(guard.summary())
```

Use the **trainer** as the target for Hugging Face or TRL. Lightning uses the same
context manager with `trainer.fit(model, train_dataloaders=loader)` inside.

```python
with wetrain.protect(trainer, max_grad_norm=10.0, lr_factor=0.5) as guard:
    trainer.train()
print(guard.committed, guard.skipped, guard.restored)
```

### What happens at the optimizer boundary

1. Inspect the gradients once per attempted update, after accumulation and any host clipping.
   For Lightning, this happens after its closure computes the gradients. A threshold of 10 will
   rarely fire if the trainer already clips at 1. Calibrate with your own measurements.
2. With non-finite gradients or a norm above your optional limit, clear gradients and skip the
   complete native write, including weight decay, Adam moments and optimizer step counters.
   The trainer can still advance its scheduler, input stream and global step.
3. Optionally reduce each parameter group's current LR. For two recovery steps with `lr_factor=0.5`,
   a schedule of 0.01, 0.008, 0.006 becomes 0.005, 0.006, 0.006 for those writes. For index
   `i = 0, ..., recovery_steps - 1` use `lr_factor + (1 - lr_factor) * i / recovery_steps`.
   A new fault restarts recovery. The original rates are restored before the next outer scheduler
   call. Run the scheduler **outside** `optimizer.step()` so it reads the scheduled LR.
4. If enabled, `rollback=True` checks weights and optimizer state after each update. A failed
   check restores both from memory and clears gradients. This adds a full copy plus finite checks
   per attempted write. Snapshots exclude module buffers, parameter group configuration, callback
   side effects, scheduler state, data, RNG and training checkpoints. Use a known-good native
   checkpoint if the state is already corrupt.

For a custom recovery budget pass `policy=wetrain.InterventionPolicy.learning_rate(min_lr=1e-6, max_calls=8)`.
See [TrainingGuard options](API_REFERENCE.md#trainingguard)
for denial behavior. The guard runs independently of trainer logging intervals. `attach` still observes
native events and cannot establish whether a guarded update was retained. Use `guard.history` for that.

**Scope.** Use eager single-process full-precision training and one native PyTorch 2.0+ SGD, Adam or
AdamW optimizer. Lightning requires automatic optimization. Call the current `optimizer.step` directly.
Cached step methods, custom optimizer wrappers, repeated closures, AMP/GradScaler, compiled steps and
sharded or distributed training are outside this contract. A scaler may skip a call before the guard
ever sees it. See [distributed coordination](#distributed-training-ddp-fsdp-nccl) for multi-rank vetoes.

## Observe native training

If the framework is already installed, run `python -m pip install wetrain==0.1.4`
in that environment. For a fresh environment choose one extra below. The example
scripts live in the repository and generate models and data locally.

| Existing object | PyPI extra | CPU quickstart | Observation |
| --- | --- | --- | --- |
| PyTorch optimizer | `wetrain[pytorch]` | [AdamW](../examples/quickstart_pytorch.py) | 24 step calls, including a gradient spike at step 8 |
| Hugging Face Trainer | `wetrain[huggingface]` | [BERT](../examples/quickstart_hf.py) | 3 updates with logged loss |
| TRL SFTTrainer | `wetrain[trl]` (Python 3.11+) | [GPT-2](../examples/quickstart_trl.py) | 2 supervised fine-tuning updates |
| Lightning Trainer | `wetrain[lightning]` | [SGD](../examples/quickstart_lightning.py) | 6 batches, 3 updates with accumulation |

Attach once per run after constructing the optimizer or trainer. For a
Hugging Face or TRL trainer, the context manager removes the callback on
normal return and on exceptions. The summary stays available after exit.

```python
import wetrain

with wetrain.attach(trainer) as monitor:
    trainer.train()
print(monitor.summary())
```

Use `trainer.fit(model, ...)` inside the same block for Lightning. For a
PyTorch loop pass the optimizer and leave the existing loop inside the block.
You can also add `monitor = wetrain.attach(optimizer)` before a loop and
call `monitor.detach()` when finished.

### Record and inspect one run

Pass a fresh `log_path="run.wtflight.jsonl"` to keep observations. To try a
complete run without changing your own code, use a new filename each time.

```bash
git clone --depth 1 --branch v0.1.4 https://github.com/isLinXu/WeTrain.git
cd WeTrain
python -m pip install "wetrain[pytorch]==0.1.4"
python examples/quickstart_pytorch.py --log-path run.wtflight.jsonl
wetrain-control replay run.wtflight.jsonl --max-grad-norm 6 --html-out report.html
```

All 24 AdamW calls ran. The report flags step 8 as the single decision a
limit of 6 would change. Replay uses the original gradients. To measure the
effect of rejecting that update, rerun training with a
[pre-update gate](../README.md#pytorch) and compare end metrics.

### What the monitor can see

- **PyTorch** samples the remaining gradients at the end of each optimizer step call. A clipped gradient gives a post-clipping norm. The optimizer has no general way to expose loss. Norm reduction and scalar reads can synchronize accelerators.
- **Trainer and SFTTrainer** report native `global_step` and sample training logs. With `logging_steps=2` and three updates, the last reported loss can be from step 2. Set `logging_steps=1` for per-step training logs. Evaluation and final runtime summaries are excluded.
- **Lightning** samples when `global_step` changes at batch end. In automatic optimization, a scalar logged as `loss` takes precedence over the batch output, which may be scaled for accumulation. Both Lightning Python namespaces are supported.
- **Replay** requires a recorded metric for the proposed rule. A missing gradient norm cannot be reconstructed from loss. Each observation is tagged `post_step` and treated as committed for comparison. A hook cannot establish that every parameter changed or undo an update.

The examples cover single-process CPU training. Use one file per run and
one writer per file. For coordinated decisions across ranks see
[distributed training](#distributed-training-ddp-fsdp-nccl). Use the
[Bridge API](#using-the-bridge-api) for agent policies and governed writes.

## Offline replay

Compare policies without modifying a trainer. CSV replay requires WeTrain
0.1.2 or later. In a fresh directory, install the package, fetch the
[six-step example](https://islinxu.github.io/WeTrain/replay_updates.csv)
and compare two gradient limits.

```bash
python -m pip install --upgrade wetrain
python -c "from urllib.request import urlretrieve; urlretrieve('https://islinxu.github.io/WeTrain/replay_updates.csv', 'replay_updates.csv')"
wetrain-control replay replay_updates.csv --max-grad-norm 6 --html-out report.html
wetrain-control replay replay_updates.csv --max-grad-norm 10 --format json
```

At 6 the candidate rejects steps 3 and 5. At 10 it matches the original decision
at every step. The HTML report lists each reason. A rollback request in a replay
is hypothetical. No training jobs are launched or checkpoints restored.

- Use a UTF-8 CSV with a header and one row per observation. The `step` column
  must contain strictly increasing nonnegative integers. Gaps are allowed.
- The optional `committed` column records whether the original loop applied
  the update (`true`/`false` or `1`/`0`). Without it the baseline assumes
  every recorded update ran.
- Only selected metric columns are read. Use `--max-grad-norm 6` for
  `grad_norm`, `--max-kl 0.1` for `kl`, or both. To map other column names,
  pass `--grad-norm-metric train/grad_norm` or `--kl-metric objective/kl`.
  Missing or empty values are errors. NaN and infinity trigger a veto.
- Without explicit limits the CLI checks KL at 0.10. Native
  `.wtflight.jsonl` logs retain their default KL key `dpo/kl_penalty`.
  Run `wetrain-control replay run.wtflight.jsonl --max-kl 0.1` to replay
  a native log. To capture one, call
  `recorder.record(step=step, learning_rate=lr, metrics=metrics, decision=decision)`
  on a `FlightRecorder("run.wtflight.jsonl")` instance, using a new file for each run. Record the decision
  that the trainer actually honored.
- The first-rejection lead uses step IDs, or the last observed step if the
  original never rejected. The legacy `estimated_saved_steps` field counts
  **logged rows** in that interval. Replay cannot infer GPU time saved or the
  model trajectory after a changed decision.

## Integration Overview

WeTrain offers two integration modes:

| Mode | Best For | How |
|------|----------|-----|
| **Managed Loop** | Full WeTrain control | `TorchExperiment.torch(...).run()` |
| **Bridge (Framework-Owned Loop)** | External frameworks own the training loop | `Experiment.bridge()` |

In **Bridge mode**, your framework drives the training loop and calls WeTrain's agent system at each step. This is the recommended integration path for HuggingFace, Lightning, DeepSpeed, etc.

See the [integration verification and support matrix](integration-support-matrix.md) for the CI jobs, conditional framework probes, and limits of the current evidence. A callback or adapter existing in the package does not by itself mean that every framework version, control action, or recovery path has passed a real-training parity check.

---

## Using the Bridge API

Preferred helper for framework-owned loops: ``ForeignTrainerAdapter`` (observe +
safe learning-rate write-back). Raw ``GenericTrainingBridge.observe_step`` remains
available when you want full control.

For observation and cooperative stopping only, the adapter can be used without
an optimizer node or native optimizer binding. In that mode, learning rate is
left unknown and governed LR write-back is unavailable until a native target is
bound.

```python
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations import ForeignTrainerAdapter, PyTorchLoopAdapter

exp = (
    Experiment("my-hf-run")
    .goal(primary_metric="loss", direction="min", target=0.1, max_steps=1000)
    .optimizer("adamw", learning_rate=2e-4)
    .interventions(InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=5, min_lr=1e-6, max_lr=1e-2))
    .agent(AdaptiveLRAgent(patience=5))
)

# Option A: convenience
adapter = exp.foreign_adapter(optimizer=optimizer)

# Option B: explicit
adapter = PyTorchLoopAdapter(bridge=exp.bridge(), optimizer=optimizer)

for step, batch in enumerate(dataloader, start=1):
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()

    result = adapter.report_step(
        {"loss": float(loss.detach())},
        step=step,
        learning_rate=optimizer.param_groups[0]["lr"],
    )
    if result.should_stop:
        break

final = adapter.finish()
```

When the active goal metric arrives less often than train updates, call
`adapter.report_evaluation(metrics, step=current_step, epoch=current_epoch)` at
the evaluation boundary and include that goal metric in `metrics`. It records
the value without incrementing the native step or publishing a duplicate
checkpoint; an approved mutation is applied before the next native update. The
supplied step must match the adapter's current step.
With distributed synchronization enabled, step and goal-metric checks run in
the shared preflight, so an invalid evaluation on one rank fails reachable
ranks together before they enter later control phases. With
`distributed_sync=False`, validation remains rank-local and the framework owns
coordination.

### Follow the experiment objective

`BaseAgent.observe(state)` and `decide(graph, state)` remain compatible with
existing agents. A goal-aware agent can override `observe_with_goal(state,
goal)` and `decide_with_goal(graph, state, goal)` to use the experiment's primary
metric and direction. The same hooks are used by synchronous and asynchronous
bridges, composed agents, and sandbox previews.
The `Goal` passed to these hooks is an isolated snapshot, so changing it cannot
mutate the active experiment objective.

`AdaptiveLRAgent` keeps its conventional `loss` / `min` defaults. Set
`metric=None` and `direction=None` when it should follow a task-specific
objective such as a reward to maximize:

```python
exp = (
    Experiment("reward-controlled-run")
    .optimizer("adam", learning_rate=1e-3)
    .goal(primary_metric="reward", direction="max", max_steps=1000)
    .interventions(InterventionPolicy.learning_rate(max_calls=8, min_lr=1e-6, max_lr=1e-2))
    .agent(AdaptiveLRAgent(metric=None, direction=None))
)
# `optimizer` is owned and created by the external training framework.
adapter = exp.foreign_adapter(optimizer=optimizer)
result = adapter.report_step({"reward": float(reward)}, step=step)
```

### Write-back and governance contract

`ForeignTrainerAdapter` writes back learning rate by default. Other resources
require an explicit `safe_actions` entry, a `NativeControlBinding`, a
`DataWeightsBinding`, or `register_writeback_hook(action, callback)`; registering
a binding or hook also opts that action into write-back. Configure an
`InterventionPolicy` rule for every resource you enable. Built-in training
mutations fail closed when their action rule is missing, even if a policy
object exists. This covers learning rate, optimizer and scheduler controls,
model structure, data controls, gradient clipping, KL/entropy coefficients,
and checkpoint restore. Since optimizer replacement also synchronizes LR,
configure both `switch_optimizer` and `adjust_learning_rate`. For agent-initiated
checkpoint recovery, compose the restore rule explicitly, for example
`InterventionPolicy.learning_rate(...).with_restore_checkpoint(max_calls=2)`;
configuring `.rollback(...)` only authorizes the runtime's configured automatic
rollback watch. For example:

```python
adapter = ForeignTrainerAdapter(
    bridge=exp.bridge(), optimizer=optimizer,
    safe_actions=("set_learning_rate", "adjust_entropy_coefficient"),
)
adapter.register_writeback_hook("adjust_entropy_coefficient", set_native_entropy_coefficient)
```

For multi-source training loops, `DataWeightsBinding` adds normalized named
source weights to the same governed path. Its `read` and `write` callbacks must
address the live sampler or dataset state consumed by the native loop.
The `write` callback replaces the complete source-weight mapping. A readback
mismatch fails the step before checkpoint publication. Readback proves that the
bound mapping changed; it does not prove that already-prefetched batches were
replaced. Integrations must define the effective boundary, for example by
rebuilding or resetting the loader at a safe epoch boundary, and test the
sources in batches actually passed to training. The binding is replayed from
the WeTrain sidecar after the framework restores its native checkpoint:

```python
from wetrain import DataWeightsBinding, InterventionPolicy, InterventionRule

source_weights = {"general": 0.8, "hard_examples": 0.2}

def write_source_weights(weights):
    source_weights.clear()
    source_weights.update(weights)

data_binding = DataWeightsBinding(
    read=lambda: source_weights,
    write=write_source_weights,
    target="trainer.sampler.source_weights",
)
exp.interventions(
    InterventionPolicy({"adjust_data_weights": InterventionRule(max_calls=4, cooldown_steps=3)})
)
adapter = exp.foreign_adapter(control_bindings={"adjust_data_weights": data_binding})
```

This contract controls named source-selection weights. The framework still owns
sampling, batching and per-example loss semantics; an adapter does not infer
that every training loop consumes source weights. A readback confirms the bound
mapping, so integrations must also test when the native loop consumes it.

For framework-specific object controls outside the built-in action set,
`NativeActionBinding` provides a narrow, checkpoint-aware extension point. Its
payload and readback use JSON values, `normalize` must be deterministic and
idempotent, and `binding_id` must stay stable across resume while the native
control keeps the same meaning. A finite action budget is mandatory; without
one the action is advertised as unsupported. The binding also cannot be watched
by `RollbackPolicy` until it has a compensation contract:

```python
from wetrain import (
    AgentDecision,
    BaseAgent,
    InterventionPolicy,
    InterventionRule,
    NativeActionBinding,
    NumericLimit,
)

loss_config = {"temperature": 1.0}

def normalize_temperature(payload):
    value = float(payload["temperature"])
    if not 0.1 <= value <= 2.0:
        raise ValueError("temperature must be between 0.1 and 2.0")
    return {"temperature": value}

temperature_binding = NativeActionBinding(
    action="set_loss_temperature",
    read=lambda: dict(loss_config),
    write=lambda value: loss_config.update(value),
    normalize=normalize_temperature,
    target="trainer.loss_config",
    binding_id="trainer.loss-temperature.v1",
    write_point="after_report_before_next_native_update",
)
class TemperatureAgent(BaseAgent):
    name = "temperature-agent"

    def decide(self, graph, state):
        current = state.native_action_control("set_loss_temperature")
        if current is None or current["value"].get("temperature") > 0.5:
            return AgentDecision(
                "set_loss_temperature", "reduce loss temperature", {"temperature": 0.5}
            )
        return None

    def apply(self, graph, mutations, decision):
        mutations.apply_native_action(decision.payload)

exp.interventions(InterventionPolicy({
    "set_loss_temperature": InterventionRule(
        max_calls=4,
        numeric_limits={"temperature": NumericLimit(min_value=0.1, max_value=2.0)},
    )
}))
exp.agent(TemperatureAgent())
adapter = exp.foreign_adapter(control_bindings={"set_loss_temperature": temperature_binding})
```

The binding normalizes before governance review, verifies exact normalized
readback, and records its value and identity in the WeTrain sidecar. After the
framework restores its native checkpoint, call
`adapter.restore_native_controls()` before the next update. A changed binding ID
fails closed. Each framework still needs to verify that its native loop consumes
the control at the declared write point.

Guardrails are validated when configured and again before review: action budgets
and cooldowns must be non-negative integers, and numeric limits must be finite
and internally consistent. `InterventionPolicy.merge(other)` intersects rules
for shared actions by keeping the smaller call budget, longer cooldown, tighter
numeric bounds, and smaller relative-change limit. Incompatible ranges are
rejected, so composing policies cannot silently weaken an existing limit.

`control_bindings` is available through the framework convenience surfaces as
well: `build_hf_trainer_callback`, `build_llamafactory_callback`,
`build_unsloth_callback`, `build_ms_swift_callback` and its registry class,
`build_yolo_adapter`, and `build_keras_callback`. The `PyTorchLoopAdapter` and
`OptaxLoopAdapter` constructors accept the same map. This forwards native
bindings to the shared governed adapter; each framework still needs a test of
the point where its native loop consumes the bound value.

The HF, LLaMA-Factory, Unsloth, MS-Swift (including its registry helpers),
YOLO, Keras, PyTorch Loop and Optax Loop builders expose
`apply_learning_rate=True` consistently. Set it to `False` when the native
framework scheduler owns LR changes; this disables LR actions only and leaves
independently bound non-LR controls subject to their normal capability and
intervention checks.

A foreign adapter's `optimizer=` accepts one native optimizer or a non-empty
sequence of optimizers. A scalar LR uses the first optimizer's first parameter
group as its reference and scales every bound group by the same factor, preserving
relative LR ratios across optimizers. The LR recorded in `TrainingState` is that
reference group's LR. A zero reference LR with nonzero sibling LRs is rejected
because its scale is undefined. Policy checks cover effective values after LR-floor
clamping, and compound decisions consume each resource's budget. Failed scalar
interventions restore control state and optimizer-group LRs; unsupported backend
mutations require explicit recovery and stop on failure.

PyTorch scalar-tensor LRs are updated in place, preserving tensor identity,
device, and dtype. This matters for captured CUDA Graphs, which keep the tensor
reference used during capture; the Agent's new LR must reach that same tensor
before the next replay.

`result.mutations` contains the complete mutation batch for the observation;
`result.last_mutation` remains available for compatibility. Distributed foreign
adapters broadcast the complete batch, control state, governance counters, declared
Agent checkpoint state and stop status from rank 0, including observation-only calls
with `run_agents=False`. Replicas validate Agent topology and configuration, then
restore declared Agent state before native writes. All ranks acknowledge this
preparation first, so a configuration or Agent restore mismatch stops the step
before any rank applies its native mutation.

By default the foreign adapter detects an initialized `torch.distributed` group.
Non-Torch distributed frameworks can provide the public `ForeignCollective`
protocol instead:

```python
from wetrain import Experiment, ForeignCollective

def build_adapter(framework_collective: ForeignCollective):
    return Experiment("external-distributed-run").foreign_adapter(
        distributed_collective=framework_collective,
    )
```

Implement `rank` and `world_size` integer properties, `all_gather_object(value)`
returning one value per rank in rank order, and `broadcast_object(value, src=0)`
returning the source rank's value. The supplied collective takes precedence over
Torch auto-detection and carries only WeTrain's small control objects. Every
rank must call the object collectives in the same order; the framework still owns
gradient/parameter synchronization, native optimizer state and checkpoints. A
custom collective does not by itself make a framework's distributed execution
path verified or supported.

Every participating rank must call `report_step` in the same order with the same
explicit step (or all use `step=None`) and write-back configuration. This includes
`apply_learning_rate`, allowed actions, and registered hook names. Rank-local log
filtering must not skip this collective boundary; for a leader-only observer,
set `distributed_sync=False` and let the framework own synchronization.
An explicit step is a non-negative integer; `bool`, floating-point, and numeric
string values are rejected. All ranks must report the same step value.
With `distributed_sync=True`, ranks must provide the same scalar metric mapping
or configure `distributed_metric_reducer` and a stable
`distributed_metric_reducer_id` on every adapter. If rank inputs differ, the
reducer receives normalized mappings in rank order and must return the same
global mapping on every rank. It must be deterministic and must not perform
collectives; WeTrain checks the result before observation. This lets the
framework choose the correct weighting for uneven batches, tokens, or masked
targets instead of assuming a plain mean. Use per-rank diagnostics for
local-only telemetry. Supply the reducer through `Experiment.foreign_adapter()`,
`ForeignTrainerAdapter`, `PyTorchLoopAdapter`, `build_hf_trainer_callback()`, the
LLaMA-Factory / Unsloth / MS-Swift callback builders, or `build_yolo_adapter()`.
The Lightning callback accepts an already configured `ForeignTrainerAdapter`.
Keras currently requires a single-worker strategy and does not use distributed
metric reduction.

Observation/serialization, external write-back, and checkpoint publication have
separate collective acknowledgements. A Python exception on any rank fails the
step on every reachable rank. The protocol checks version, report sequence and
phase, and refuses stale control messages or mismatched steps. Rank 0 saves the
control-plane checkpoint only after all ranks acknowledge write-back; checkpoint
failures also propagate. Bound optimizers with invalid parameter groups and
native argument setters that reject writes raise errors instead of recording success.
Each report adds four phase acknowledgements (five when checkpointing is requested),
including the native-control read, alongside the control-state broadcast. A
rank-metric reducer adds one acknowledgement only when it is needed. Choose a
common reporting cadence across ranks; use
`save_checkpoint=False` at boundaries that do not need a control checkpoint.

Failures mark the bridge `failed`, set `mutation_recovery_required`, and record
the phase/sequence/error in `state.diagnostics["foreign_control_error"]`. A failed
adapter rejects further reports; `observe_error` returns `False` and `finish`
preserves failure instead of advertising a control-only recovery. A rank may already have performed a local write
before another rank fails: this is a coordinated stop, **not an atomic rollback**
of arbitrary hooks or optimizer changes. Restore the framework's native checkpoint
and the corresponding WeTrain state on all ranks, then construct new adapters.
Native framework checkpoints remain authoritative. Abrupt process loss or a rank
that never enters the collective still relies on the process-group timeout and
the launcher's recovery handling.

When the native training loop itself raises, call `adapter.observe_error(exc)` in
its exception handler. Foreign adapters always report `can_recover=False` for
this path, even when WeTrain sidecars exist, and latch the adapter until the
framework has restored its model, optimizer, data and worker state. Restore the
matching WeTrain sidecar, bind the recovered native targets and create a new
adapter before resuming. The Lightning callback invokes this path from Lightning's
`on_exception` hook; other framework callbacks cannot infer native recovery from
the control-plane checkpoint. An exception reported after the run is already
terminal remains telemetry and does not rewrite the terminal status. In
distributed runs, `observe_error` is rank-local telemetry rather than a collective
failure protocol; the framework or launcher must propagate the failure to all
reachable ranks and coordinate native recovery.

For a framework whose callback API has no reliable exception hook, wrap the
entire native call in `native_training_session()`. It defers callback `finish()`
until `trainer.fit()` / `trainer.train()` returns, marks and finalizes the run as
failed on an uncaught exception, then re-raises that original exception:

```python
callback = build_hf_trainer_callback(exp.bridge(), optimizer=optimizer)
trainer.add_callback(callback)
with callback.adapter.native_training_session():
    trainer.train()
```

This wrapper owns no training steps; the framework still owns updates and native
checkpoint recovery. In distributed runs, each process must enter the wrapper and
all ranks must use the same control protocol. With an active process group and
`distributed_sync=True`, scope exit exchanges success/failure and stops all
reachable ranks that reach the boundary. A rank lost or stuck inside the native
framework still depends on the process-group timeout and launcher recovery.

`tests/integration/test_foreign_batch_sync.py` verifies these boundaries with real
two-process CPU Gloo, including rank-local failure injection, Agent-state
synchronization, and configuration mismatch before write-back. This does not certify
GPU/NCCL or multi-node production recovery.

The same test module writes beyond the default checkpoint retention count, then
restarts both ranks through `resume()` with pruning enabled. It compares the restored
Agent state, governance counters, and next LR decision with an uninterrupted run.
This verifies control-plane restart behavior and concurrent pruning with CPU Gloo;
the test optimizer is a scalar stand-in and does not verify a framework's native
model, optimizer, data-loader, or worker-state restoration.

Managed and `ForeignTrainerAdapter` WeTrain sidecars retain intervention counts
and cooldown steps. Restoring an older checkpoint within a process does not
refund already consumed budgets. They also preserve active rollback watches,
including the pre-intervention graph and state snapshot plus the owning Agent
path. Resume validates the saved rollback policy and Agent identity before
resuming control state, then binds the watch to the new runtime timeline. Managed
restore performs this validation before loading native weights; a foreign
framework loads its own checkpoint first and validates the WeTrain sidecar before
the next update. A fresh execution spec carries policy configuration but does
not carry an in-flight watch.

With `distributed_sync=True`, the rank-0 foreign control payload also carries
active rollback watches to peer runtimes. Each rank rebinds the watch to its
local Agent and timeline; a triggered rollback clears the watch on every rank.
CPU Gloo coverage verifies the watch remains active across steps and that native
LR write-back returns to the saved value after rollback.

When an Agent declares resumable state or static configuration, the WeTrain
control-plane checkpoint schema v3 preserves the full Agent tree by child-index
path, class and name, including nodes without private state. An Agent can expose static,
behavior-affecting options through `checkpoint_config()`; declared
configuration mismatches fail before native weights are loaded. Stateful custom
Agents provide JSON-native `checkpoint_state()`, side-effect-free
`validate_checkpoint_state(state)`, and `load_checkpoint_state(state)` hooks.
Built-in state recovery covers `StatefulAgent` lifecycle, StageMachine,
adaptive/smoothed/gradient-statistics policies, LLM token budget and feedback,
`AgentPolicyAdapter`, schedule/stop policies, and safety-guard cooldowns. Built-in
Agents with decision-affecting constructor options save a JSON-native
configuration snapshot. The LLM client contributes its class and model name by
default; custom clients can implement `checkpoint_config()` and must omit
credentials. Custom Agents should declare their own configuration. Stateless
Agents that declare neither state nor configuration do not add an Agent
checkpoint contract. Legacy schema v1/v2 is migrated only when embedded state or
old flat configuration proves a match; otherwise resume fails closed. Foreign
native framework checkpoints remain framework-owned. A WeTrain sidecar can restore
declared Agent state, and distributed Foreign calls synchronize that state from
rank 0, but the external framework must restore its own model, optimizer,
data-loader and worker-local state.

Checkpoint recovery stages control state, graph, and intervention counters before
loading declared native weights. Invalid control payloads or missing sidecars leave
the current state untouched. A native loader exception may follow partial model or
optimizer changes: it marks the runtime failed with `checkpoint_restore_error` and
`mutation_recovery_required`. The same runtime refuses training, bridge observations,
and checkpoint publication until a sidecar restore succeeds; restoring control state
alone cannot clear this requirement. Torch optimizer load errors propagate instead
of silently continuing with a fresh or incompatible optimizer. Foreign frameworks
still own native recovery and must restore their own checkpoints.
For direct `ForeignTrainerAdapter` use, restore the matching sidecar with
`restore_checkpoint(step=...)`, then call `restore_native_controls()` after all
native targets are bound and before the next update. This replays governed LR,
scalar and data-weight bindings, trainer-argument values, and write-back hooks from the sidecar;
missing targets or failed readback stop recovery. The adapter blocks training and
sidecar publication while replay is pending. Built-in HF, YOLO, and Lightning
callbacks perform this step at their native-target-ready lifecycle hook.

Local JSON and byte-sidecar writes use a flushed temporary file followed by atomic
replacement. `LocalStorageBackend` uses the same mechanism and excludes temporary
files from listings. For byte-exporting backends (including `TorchRuntimeAdapter`),
weights are saved to a unique `step-NNNNN.weights-<generation>.pt` file before JSON
publication. The JSON's `torch_weights_ref` records the generation, step, byte size,
and SHA-256. Recovery verifies the exact referenced bytes before native loading;
missing or corrupt generations never fall back to a fixed-name sidecar. The JSON
replacement is the publication point, so a same-step overwrite preserves a complete
old or new pair. Legacy JSON without a reference still reads its original
`step-NNNNN.weights.pt` sidecar, including after a same-step upgrade.

Old generations remain available for readers that already loaded old JSON.
`delete_step` / `prune_keep_last` remove all generations of deleted steps; cleanup
must not overlap saves or restores. Failed or uncertain saves can leave unreferenced
weights. After stopping writers and readers, `delete_weights(step)` can remove all
weights of an unpublished step. There is no automatic orphan collection; repeated
same-step saves retain generations until that step is deleted. Failed metadata
deletion retains weights, and pruning reports the failure.

This protocol assumes atomic per-object replacement and read-after-write visibility
from a remote backend. It does not provide a distributed transaction, guarantee
directory durability after power loss, or authenticate checkpoint contents. Custom
path-based native savers and separate legacy `save_weights_bytes` / `save` calls
retain their own publication guarantees. Use this version of WeTrain to read new
manifests: older releases do not understand generation references. Foreign native
checkpoints remain authoritative.
Operator stops and agent early stops remain terminal across subsequent observations.
Remote approvals are one-shot and still pass current governance and RSI checks.

### YOLO / LLaMA-Factory

```python
from wetrain.integrations import attach_yolo_callbacks, build_yolo_adapter, build_llamafactory_callback

# Ultralytics YOLO
yolo_cb = build_yolo_adapter(exp.bridge(), optimizer=getattr(trainer, "optimizer", None))
attach_yolo_callbacks(yolo_model, yolo_cb)

# LLaMA-Factory / HF Trainer
hf_cb = build_llamafactory_callback(exp.bridge(), optimizer=optimizer)
# trainer.add_callback(hf_cb)
```

`attach_yolo_callbacks` registers `on_fit_epoch_end` by default, so decisions use
the post-validation boundary. For a framework that only emits training epoch end,
pass `epoch_boundary="train"`. If methods are registered manually at both
boundaries, the same epoch updates metrics but only advances and decides once.
The adapter tracks `on_train_epoch_start` and ignores Ultralytics' extra
`on_fit_epoch_end` from final best-checkpoint evaluation, so it cannot create a
phantom training step or LR intervention after training. When Ultralytics uses
`LambdaLR`, the adapter adjusts its base rates so the next scheduler step still
produces the governed LR; unsupported scheduler shapes fail closed. Optional
manual `on_train_batch_end` registration only propagates an existing stop flag;
it does not report metrics or advance WeTrain state. Ultralytics calls this hook
for every batch, including batches where gradient accumulation defers the
optimizer update, while its reserved `optimizer_step` callback is not called by
the default training loop. The adapter therefore keeps control at the epoch
boundary until the framework exposes a reliable optimizer-update and matching
resume contract. HF callbacks decide at most once per global step and only when
that log contains the configured primary metric; evaluation-only logs still
update observed state.

YOLO sidecars are published only after `on_model_save` confirms that the native
checkpoint for the same epoch exists. On native resume, `on_train_start` requires
and restores the sidecar at `trainer.start_epoch`, then reapplies a previously
governed LR to the restored optimizer and scheduler before the next update. This
handles the case where YOLO saves the optimizer before its post-validation Agent
decision. A recovery run needs native checkpoint saving enabled and the same
WeTrain artifact directory and experiment name.

### Outer-loop auto-tuning (trial search)

```python
from wetrain.integrations import ForeignTrialConfig, run_foreign_autotrain

report = run_foreign_autotrain(
    question="Which YOLO hyp works best?",
    trials=[
        ForeignTrialConfig(name="a", params={"lr0": 0.01}),
        ForeignTrialConfig(name="b", params={"lr0": 0.001}),
    ],
    launch=lambda params: run_yolo_once(params),  # your launcher
    primary_metric="loss",
    direction="min",
)
```

Return the exact requested metric, for example `{"metrics": {"accuracy": 0.9}}`
when using `primary_metric="accuracy"`. A missing accuracy is excluded from
selection even if loss is present. Explicit `metric` takes precedence over a
named top-level metric, which takes precedence over the nested `metrics` value;
an explicit null/invalid value is not hidden by a fallback.

Trials must finish in `completed`, `goal_reached`, `max_steps_reached` or `stopped`
and supply a finite scalar for the selected objective. Failed, incomplete and
invalid-metric trials remain in the report with `selection_exclusions`, but do
not contribute to the winner or finding evidence. Map external status names
explicitly. If all trials are excluded, `report.passed` is false and
`report.best_run` is `None`. See the [research selection contract](API_REFERENCE.md#research-trial-metric-and-selection-contract).

### RLVR / GRPO Loops (`veRL`, `TRL`): Avoiding False Positives & KL Deadlock

Do not reuse SFT `PreCommitGatePolicy` defaults on on-policy GRPO / RLVR loops:
`pg_loss` oscillates near zero (causing `max_loss_ratio` false positives), the
default `kl_metric="dpo/kl_penalty"` misses the canonical RL adapter alias `"kl"`,
and skip-only tight `max_kl` vetoes freeze training above the threshold without
pulling `pi_theta` back toward `pi_ref`. Use `PreCommitGatePolicy.for_rlvr()`
paired with `AdaptiveKLLRController` (see the study of 55 `veRL 0.8.0` GPU attempts
using veRL primitives with Hugging Face rollouts, including comparison arms without this controller, in
[WeTrain_veRL_RLVR_Verification_2026-12-28.md](experiments/WeTrain_veRL_RLVR_Verification_2026-12-28.md)):

```python
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations.verl import build_verl_adapter
from wetrain.orchestration import AdaptiveKLLRController, RLVRCurriculumController, TrustRegionConfig

gate = PreCommitGate(PreCommitGatePolicy.for_rlvr())  # non-finite guard only; max_loss_ratio=None, kl_metric="kl"
tr_ctrl = AdaptiveKLLRController(TrustRegionConfig(base_lr=1e-5, base_kl_coef=0.01))
curriculum = RLVRCurriculumController(min_group_size=4, max_group_size=8)
adapter = build_verl_adapter(bridge, optimizer=optimizer, learning_rate=1e-5, pre_commit_gate=gate)
```

### Bridge.observe_step() Signature

```python
result = bridge.observe_step(
    metrics={"loss": loss},
    step=step,
    epoch=epoch,
    optimization={"learning_rate": lr},
)
# result.should_stop / result.mutations / result.last_mutation / result.state
```

---

## ArchitectureResolver: Extending Model/Loss Types

WeTrain uses a **route-table + strategy pattern** for model and loss serialization. New types can be registered without modifying core code.

### Registering a Custom Model Type

```python
from torch import nn
from wetrain import ArchitectureResolver, register_module_builder

class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        ...

def extract_transformer_block_kwargs(module):
    return {
        "d_model": module.attention.embed_dim,
        "nhead": module.attention.num_heads,
        "dropout": module.attention.dropout,
    }

# One-time registration
ArchitectureResolver.register_model(TransformerBlock, extract_transformer_block_kwargs)
register_module_builder("TransformerBlock", TransformerBlock)
```

`ArchitectureResolver` supplies model constructor arguments for the current
process. For JSON execution specs that must reconstruct the model in spawned
DDP workers, use an explicit `TorchModelCodecRegistry` instead (or alongside
the resolver for existing callers). The codec encoder must return only
JSON-native configuration, and the builder must reproduce the exact module
class. WeTrain stores the model's full `state_dict`; the codec owns its complete
module tree.

```python
from wetrain import TorchModelCodecRegistry

def encode_transformer_block(module):
    return {
        "d_model": module.attention.embed_dim,
        "nhead": module.attention.num_heads,
        "dropout": module.attention.dropout,
    }

def build_transformer_block(config):
    return TransformerBlock(**config)

model_codecs = TorchModelCodecRegistry().register(
    "my_project.transformer_block.v1",
    TransformerBlock,
    encode_config=encode_transformer_block,
    build=build_transformer_block,
)
spec = exp.export_execution_spec(model_codecs=model_codecs)
result = exp.run_distributed(model_codecs=model_codecs)
```

Define the model class and codec functions at module scope for spawn-based
execution. Do not put import paths or executable code in the spec.

### Registering a Custom Optimizer Type

Managed Torch specs can rebuild custom optimizers through
`TorchOptimizerCodecRegistry`. The codec stores JSON constructor configuration,
optimizer state, and parameter-group membership by model parameter name. Its
builder receives the ordered parameter groups as lists of `Parameter` objects;
restoration verifies the exact optimizer type, configuration, and group layout
before loading momentum or other optimizer state.

```python
from torch.optim import SGD
from wetrain import TorchOptimizerCodecRegistry

class ScaledSGD(SGD):
    def __init__(self, params, *, scale, **kwargs):
        self.scale = float(scale)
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

Every optimized parameter must belong to the serialized model. Keep codec
classes and functions at module scope for spawn-based workers. The registry is
trusted caller code; the spec never imports code from a JSON optimizer name.

### Registering a Custom Scheduler Type

Custom schedulers in Managed Torch execution specs use
`TorchSchedulerCodecRegistry`. The spec carries a stable codec ID, JSON
constructor configuration and scheduler `state_dict`. Reconstruction checks
that the codec builds the exact scheduler type with the encoded configuration,
binds it to the restored optimizer, and still matches that configuration after
loading state. Spawn workers receive only codecs referenced by the spec.

```python
from torch.optim.lr_scheduler import StepLR
from wetrain import TorchSchedulerCodecRegistry

class ScaledStepLR(StepLR):
    def __init__(self, optimizer, *, step_size, gamma, scale):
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

For saved specs, pass the same trusted registry to
`run_spec(spec, scheduler_codecs=...)` or
`run_distributed_spec(spec, scheduler_codecs=...)`. Keep the scheduler class
and codec functions at module scope for spawn workers. This codec controls
reconstruction only; LR write-back remains governed by the existing
intervention policy and optimizer binding.

### Registering a Custom Loss Type

For Managed Torch execution specs, use an explicit codec so JSON specs and
spawned workers rebuild the same loss configuration and buffers. Keep the
builder and encoder at module scope. Trainable loss parameters are currently
rejected by execution specs because optimizer parameter ownership is modeled
for the network only.

```python
from torch import nn
from wetrain import TorchLossCodecRegistry

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ...

def encode_focal_loss(loss_fn):
    return {"alpha": loss_fn.alpha, "gamma": loss_fn.gamma, "reduction": loss_fn.reduction}

def build_focal_loss(config):
    return FocalLoss(**config)

loss_codecs = TorchLossCodecRegistry().register(
    "my_project.focal_loss.v1",
    FocalLoss,
    encode_config=encode_focal_loss,
    build=build_focal_loss,
)
spec = exp.export_execution_spec(loss_codecs=loss_codecs)
result = exp.run_distributed(loss_codecs=loss_codecs)
```

`ArchitectureResolver.register_loss(...)` can still provide constructor
extraction in the current process, but it does not transfer a builder to
spawned workers. The builder runs during parent-side preflight and in each
worker, so keep it deterministic and side-effect-free. The spec stores only
the codec ID, JSON configuration and loss `state_dict`; no class is imported
from the spec.

### Querying Supported Types

```python
model_types = ArchitectureResolver.supported_model_types()
loss_types = ArchitectureResolver.supported_loss_types()
```

---

## Auxiliary Loss Aggregation

Models with auxiliary losses (MoE load balancing, contrastive regularization, knowledge distillation) can implement the `AuxiliaryLossProvider` protocol.

### Making Your Module Compatible

Simply add an `auxiliary_losses()` method that returns a `dict[str, Tensor]`:

```python
import torch
from torch import nn

class MoELayer(nn.Module):
    def __init__(self, d_model, num_experts):
        super().__init__()
        self.experts = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_experts)])
        self.gate = nn.Linear(d_model, num_experts)

    def forward(self, x):
        gates = self.gate(x)
        # ... mixture-of-experts forward ...
        return output

    def auxiliary_losses(self) -> dict[str, torch.Tensor]:
        """Called automatically by TorchRuntimeAdapter during training."""
        return {
            "load_balance": self._load_balance_loss(),
            "router_z_loss": self._router_z_loss(),
        }
```

### Configuring Weights

```python
from wetrain import TorchExperiment, ExecutionConfig

exp = TorchExperiment("moe-training")
exp.torch(
    model=model,
    optimizer=optimizer,
    dataloader=dataloader,
    loss_fn=loss_fn,
    auxiliary_loss_weights={"load_balance": 0.01, "router_z_loss": 0.001},
    auxiliary_loss_default_weight=0.05,
)
```

The managed training step uses this aggregator during its real forward/backward
pass; scalar auxiliary tensors retain their autograd graph. Unspecified weights in
`TorchExperiment.torch` default to `1.0`; the standalone `AuxiliaryLossAggregator`
default remains `0.1`. Weighted values are reported in
`outputs["diagnostics"]["auxiliary_losses"]`. Set weights explicitly when migrating
models whose auxiliary losses previously did not affect training.

### Manual Collection (Bridge Mode)

```python
from wetrain import AuxiliaryLossAggregator

aggregator = AuxiliaryLossAggregator(
    weights={"load_balance": 0.01},
    default_weight=0.05,
)
aux_total, aux_details = aggregator.collect(model)
total_loss = primary_loss + aux_total
```

### Checking for Auxiliary Loss Providers

```python
from wetrain import has_auxiliary_losses

if has_auxiliary_losses(model):
    print("Model has auxiliary losses that will be auto-collected.")
```

---

## Distributed Training: DDP, FSDP, NCCL

### DDP with NCCL Backend

```python
from wetrain import ExecutionConfig

execution = ExecutionConfig(
    mode="ddp",
    world_size=4,
    rank=rank,
    ddp_backend="nccl",  # Automatically falls back to gloo if NCCL unavailable
    sync_metrics=True,
)

exp = TorchExperiment("ddp-run")
exp.torch(
    model=model,
    optimizer=optimizer,
    dataloader=dataloader,
    loss_fn=loss_fn,
    device=f"cuda:{rank}",
    execution=execution,
)
result = exp.run()
```

### FSDP (FullyShardedDataParallel)

```python
from wetrain import ExecutionConfig, FSDPConfig

fsdp_cfg = FSDPConfig(
    shard_strategy="full",         # "full", "shard_grad_op", "no_shard"
    use_orig_params=True,         # Required for optimizer compatibility
    mixed_precision="bf16",       # "bf16", "fp16", or None
    wrap_min_num_params=1_000_000, # Auto-wrap threshold
)

execution = ExecutionConfig(
    mode="fsdp",
    world_size=8,
    rank=rank,
    fsdp_config=fsdp_cfg,
    sync_metrics=True,
)

exp = TorchExperiment("fsdp-run")
exp.torch(
    model=model,
    optimizer=optimizer,
    dataloader=dataloader,
    loss_fn=loss_fn,
    device=f"cuda:{rank}",
    execution=execution,
)
result = exp.run()
```

### Backend Resolution Logic

| Configured Backend | NCCL Available | Effective Backend |
|--------------------|----------------|-------------------|
| `nccl`             | Yes            | `nccl`            |
| `nccl`             | No             | `gloo` (fallback) |
| `gloo`             | Any            | `gloo`            |
| FSDP mode          | Yes            | `nccl`            |
| FSDP mode          | No             | `gloo`            |

### Launching Multi-Process Runs

Do **not** expect single-process ``TorchExperiment.run()`` with ``world_size>1``
and no launcher to become multi-rank training. Without ``init_method`` it soft-
falls back to one process (or raises if ``strict_distributed=True``).

Use one of:

1. ``TorchExperiment.run_distributed()`` / ``run_distributed_spec`` (local spawn, auto ``file://``)
2. External ``torchrun`` / DeepSpeed launcher with ``init_method="env://"``

```python
from wetrain import ExecutionConfig, TorchExperiment, run_distributed_spec

exp = (
    TorchExperiment("ddp-run")
    .torch(..., execution=ExecutionConfig(mode="ddp", world_size=2, ddp_backend="gloo"))
    .goal(primary_metric="loss", direction="min", max_steps=10)
)

# Option A: convenience wrapper (same as run_distributed_spec(export_execution_spec()))
result = exp.run_distributed(timeout_seconds=300.0)

# Option B: torchrun-compatible env rendezvous inside the local spawn harness
spec = exp.export_execution_spec()
spec.execution.init_method = "env://"
result = run_distributed_spec(spec, timeout_seconds=300.0)

if result.success:
    print(f"All {result.requested_world_size} ranks completed successfully.")
else:
    for rank_result in result.completed_ranks:
        if rank_result.error:
            print(f"Rank {rank_result.rank}: {rank_result.error}")
```

Checkpoints are written by **rank 0 only**; non-zero ranks barrier and skip the write.
Torch weight sidecars work with both local files and ``StorageBackend`` (local/S3/GCS/memory).

``TorchExperiment.export_execution_spec()`` preserves the constructor
configuration of built-in Agents and the experiment's ``InterventionPolicy``.
It also carries the ``RollbackPolicy`` and static options for an attached
``AgentPolicyAdapter``. The adapter receives intervention outcomes from the
rollback watch, so configure ``.rollback(actions={"adjust_learning_rate"}, ...)``
for the actions whose feedback should adapt the policy.
This includes training, safety, module-control, and RL agents such as
``AdaptiveLRAgent``, ``StageMachineAgent``, ``GradientClipAgent``, and
``KLDivergenceGuard``. ``CompositeAgent`` and ``ChainedAgent`` are represented
as recursive trees, preserving child order and nested composition semantics.
Each worker reconstructs the tree through a fixed allowlist, and the
distributed decision path keeps accepted mutations consistent across ranks.
Agent instances and their in-memory decision history are not pickled into the
spec; a spec run starts fresh Agent and policy-adapter feedback state.

Custom Agent classes and ``LLMAdvisorAgent`` (whose client must be configured
by trusted application code) currently raise ``ValueError`` during spec export,
before workers launch, instead of being silently dropped or dynamically
imported. This limit applies to spec-based launches; direct
``TorchExperiment.run()`` uses the configured in-process Agent instances.

---

## Gradient Checkpointing Safety

Gradient checkpointing trades compute for memory by recomputing activations during backward. WeTrain ensures safe integration with:

### Automatic Safety Guards

1. **Always uses `use_reentrant=False`** — avoids double-recompute conflicts with FSDP/DDP
2. **Excludes stateful modules** — BatchNorm (running stats), MoM accumulators, and `AuxiliaryLossProvider` modules are never checkpointed
3. **Allow-list filtering** — selectively checkpoint specific layers

### Configuration

```python
from wetrain import ExecutionConfig, GradientCheckpointingConfig

gc = GradientCheckpointingConfig(
    enabled=True,
    checkpoint_layers={"transformer.layer.0", "transformer.layer.1"},
    use_rng=True,  # Deterministic but slower
)

execution = ExecutionConfig(
    mode="fsdp",
    world_size=4,
    rank=rank,
    gradient_checkpointing=gc,
)
```

### How It Works Internally

When `gradient_checkpointing.enabled=True`, the `TorchRuntimeAdapter`:

1. Walks the model tree to find eligible submodules
2. Skips modules flagged by `_is_stateful_module()` (BatchNorm, auxiliary-loss providers, MoM trackers)
3. Applies `use_reentrant=False` checkpointing to each eligible module's forward method
4. Preserves the original forward method semantics

---

## Framework-Specific Recipes

### Ultralytics YOLO

```bash
PYTHONPATH=src python3 examples/yolo_wetrain_demo.py          # simulated trainer
PYTHONPATH=src python3 examples/yolo_wetrain_demo.py --real   # needs ultralytics + coco8
```

Offline real-framework regressions build a random-init model and tiny local
detection dataset, then check observe-only equivalence and governed LR against
a manual native reference on CPU and, when available, CUDA:
`tests/integration/test_foreign_framework_e2e.py::test_real_ultralytics_yolo_lr_and_stop_match_native_references`.
Evidence and its limits are recorded in
[the Ultralytics CPU control report](experiments/WeTrain_ULTRALYTICS_CPU_CONTROL_2026-11-14.md)
and the [CUDA control report](experiments/WeTrain_CUDA_CONTROL_2026-11-14.md).

`attach_yolo_callbacks` defaults to `epoch_boundary="fit"`, which runs after
validation. When the Goal uses a validation objective such as `map50`,
`map50_95`, `precision`, `recall`, or an explicit `val/*` key, WeTrain marks the
observation as `evaluation` while applying governed changes before the next
epoch. Ultralytics also calls `on_fit_epoch_end` for final best-model evaluation;
that event remains excluded from training progress and Agent decisions. Use
`epoch_boundary="train"` when the objective is training-only and should be
observed before validation. See the [Ultralytics callback contract](https://docs.ultralytics.com/usage/callbacks)
for hook timing.

`test_real_ultralytics_yolo_native_checkpoint_resumes_matching_sidecar` raises a
controlled interruption exception after both the native epoch checkpoint and
WeTrain sidecar are published, then creates a fresh YOLO trainer and WeTrain
adapter. It restores the sidecar and verifies that the next epoch's LR, model,
optimizer, and loss match a manual native-LR resume from the same checkpoint. The
test uses the locally installed Ultralytics 8.4.101 fork; its native resume
checkpoint preserves EMA/optimizer semantics, so this comparison does not claim
bitwise model/optimizer equality with an uninterrupted run.

```python
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations import attach_yolo_callbacks, build_yolo_adapter

exp = (
    Experiment("yolo-wetrain")
    .optimizer("sgd", learning_rate=0.01)
    .goal(primary_metric="loss", direction="min", max_steps=300)
    .interventions(InterventionPolicy.learning_rate(max_calls=6, cooldown_steps=2, min_lr=1e-5, max_lr=0.1))
    .agent(AdaptiveLRAgent(patience=2))
)
callbacks = build_yolo_adapter(exp.bridge())
attach_yolo_callbacks(yolo_model, callbacks)
# yolo_model.train(...)  # native YOLO checkpoints remain source of truth
```

For named source weights, YOLO still requires a caller-owned sampler. Pass a
`DataWeightsBinding` through `build_yolo_adapter(..., control_bindings=...)` and
provide a `DetectionTrainer`/`get_dataloader` implementation whose batch sampler
reads that live mapping. With `workers=0`, weights written after validation are
consumed by the next epoch's sampler iteration in the tested setup. With worker
prefetch enabled, pending batches may still use the old weights; for the tested
Ultralytics `InfiniteDataLoader`, reset the loader after the governed write at
the epoch boundary if the next epoch must use the new mapping. The tests verify
the batches actually loaded, not only the binding readback. They use a custom
sampler and do not claim built-in weighting support. See the [YOLO data-weight
evidence note](experiments/WeTrain_ULTRALYTICS_DATA_WEIGHTS_2026-11-15.md).

### HuggingFace Trainer / LLaMA-Factory

```bash
pip install -e ".[huggingface]"
PYTHONPATH=src python3 examples/hf_trainer_wetrain_demo.py
PYTHONPATH=src python3 examples/llamafactory_wetrain_demo.py  # offline callback simulation
```

Install a PyTorch build that matches the host before the extra above. The
`huggingface` extra provides Transformers and Accelerate; TRL, LLaMA-Factory,
Unsloth and MS-Swift must be installed separately with versions compatible with
the selected Trainer stack.

```python
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations import build_hf_trainer_callback

exp = (
    Experiment("hf-wetrain")
    .optimizer("adamw", learning_rate=2e-4)
    .goal(primary_metric="loss", direction="min", target=0.5, max_steps=10000)
    .interventions(InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=20, min_lr=1e-6, max_lr=1e-2))
    .agent(AdaptiveLRAgent(patience=3))
)
callback = build_hf_trainer_callback(exp.bridge(), optimizer=optimizer)
# HF default schedulers overwrite optimizer LR each step — use a hold/no-op
# scheduler when WeTrain may mutate LR (see examples/hf_trainer_wetrain_demo.py).
# trainer = Trainer(..., callbacks=[callback], optimizers=(optimizer, hold_scheduler))
# trainer.train()
```

HF `Trainer` saves the authoritative model/optimizer/RNG checkpoint first;
`on_save` then publishes a WeTrain sidecar for the same `global_step`. On
`trainer.train(resume_from_checkpoint=...)`, `on_train_begin` restores that exact
sidecar after HF has restored its native checkpoint. Agent state, intervention
budgets, graph and observed training state therefore resume together, while the
framework remains responsible for model, optimizer and data-loader state.
The callback then reapplies governed native controls from the sidecar after the
Trainer optimizer and arguments are available; a missing target fails closed
before training continues.
Use HF's `resume_from_checkpoint` to select the recovery point; do not select an
independent latest sidecar with `Experiment.resume()`, because it may not match
the native checkpoint being restored.
HF calls `on_save` only on the process that writes its native checkpoint, so the
callback writes the sidecar on global rank 0 without waiting for other ranks.
`on_train_begin` runs on each rank; sidecar restore reads on rank 0, broadcasts
the payload, and requires every rank to restore successfully before training.
For distributed callback control, every rank must reach each `on_log`,
`on_evaluate`, and save-scheduled `on_step_end` boundary in the same order so
the callback's collective decision and write-back checks can complete.
`on_step_end` only reconciles progress when HF is about to save; ordinary
optimizer updates do not create extra Bridge timeline entries. A two-rank CPU
Gloo test now exercises a real Trainer wrapped in
`DistributedDataParallel`, including baseline/observe and manual-native/Agent LR
comparisons; see the [HF Trainer DDP evidence note](experiments/WeTrain_HF_TRAINER_DDP_CPU_CONTROL_2026-11-14.md).
The same test module also stops a real two-rank run at step 2, resumes from
HF's native checkpoint with the matching WeTrain sidecar, and compares the
rank-local sample sequence, loss, model, SGD momentum, Agent state and LR
trajectory against an uninterrupted run; see the [joint recovery evidence](experiments/WeTrain_HF_TRAINER_DDP_RESUME_2026-11-14.md).
The shared callback consumes training metrics at `on_log`, validation metrics at
`on_evaluate`, and reconciles the exact native `global_step` at a
save-scheduled `on_step_end` before HF writes its checkpoint. Training logs may
therefore be sparse, and `log_every` filters training observations without
filtering validation results or checkpoint alignment. `on_save` publishes the
sidecar on the native checkpoint writer rank; a step mismatch still fails
closed. Sidecar checkpoints must remain enabled to resume WeTrain state; a
native resume without a matching sidecar fails closed. HF writes its native
checkpoint before the sidecar, so a sidecar publication failure can leave an HF
checkpoint that is not resumable with WeTrain until its matching sidecar is
restored.

HF names validation metrics with the `eval_` prefix. Set the Goal to that exact
name (for example, `primary_metric="eval_loss"`) to let Agents decide after
evaluation and apply governed LR changes before the next training update. HF
may report the same evaluation through both `on_log` and `on_evaluate`; the
shared callback deduplicates that event at the same native step. Validation
metrics are still processed when `log_every` would filter ordinary training
logs.

When the callback has a native optimizer or `LearningRateBinding`, it reads the
live LR from that binding instead of trusting `learning_rate` log metadata.
Some Trainer/Accelerate combinations report scheduler LR one callback behind;
feeding that value back as observed state can undo a prior Agent write. The
real-Trainer CPU and CUDA cases compare baseline and controlled parameter updates
against native reference trajectories in
`tests/integration/test_foreign_framework_e2e.py`; the exact environment and
scope are recorded in the
[HF Trainer evidence note](experiments/WeTrain_HF_TRAINER_NATIVE_CONTROL_2026-11-14.md)
and the [single-device CUDA evidence note](experiments/WeTrain_CUDA_CONTROL_2026-11-14.md).
The same real-Trainer matrix verifies `GradientClipAgent` writing the live
`TrainingArguments.max_grad_norm` through `NativeControlBinding` on CPU and
single-device CUDA; HF's `grad_norm` log field is mapped to WeTrain's shared
`gradient_norm` signal.
The native-checkpoint resume regression splits a four-step CPU run at step 2,
resumes through HF's `resume_from_checkpoint`, and compares the final model,
SGD momentum state, LR trajectory, Agent state, and intervention count with the
uninterrupted run.

`build_hf_trainer_callback(..., control_bindings=...)` accepts the same
`DataWeightsBinding` map as `Experiment.foreign_adapter`. Hugging Face does not
define named source-weight semantics, so connect the binding to a custom live
sampler that reads the weights when it selects a source; `Trainer` still owns
the batch loop. With Transformers 5.19.0 / Accelerate 1.15.0, its
`DataLoaderShard` reads one batch ahead. A data-weight change made at `on_log`
therefore leaves that already-prefetched batch unchanged and is consumed by a
later batch. Keep `dataloader_num_workers=0` while verifying this boundary, and
test sampler consumption as well as binding readback. The real Trainer
regression compares baseline, observe-only, manual native control and Agent
control, including model/optimizer state and consumed source weights; see the
[HF data-weight evidence note](experiments/WeTrain_HF_TRAINER_DATA_WEIGHTS_2026-11-15.md).

A/B smoke (observe-only vs StageMachine LR)::

```bash
PYTHONPATH=src python3 examples/hf_trainer_wetrain_demo.py --ab --max-steps 20
```

LLaMA-Factory shares the same TrainerCallback protocol via `build_llamafactory_callback`
(framework tag differs; observe + safe LR sync are identical).
```

### PyTorch Lightning

Install the optional framework extra after installing the compatible PyTorch
build:

```bash
pip install -e ".[lightning]"
```

For callback-based integration, build one WeTrain callback and place it before
Lightning's checkpoint callback. WeTrain observes `training_step` outputs after
each completed training batch, applies governed LR changes before the next batch,
and forwards its stop decision to Lightning:

```python
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy, build_lightning_callback

experiment = (
    Experiment("lightning-run")
    .artifacts("artifacts")
    .optimizer("adam", learning_rate=1e-3)
    .goal(primary_metric="loss", direction="min", max_steps=100)
    .interventions(InterventionPolicy.learning_rate(max_calls=5, cooldown_steps=2, min_lr=1e-6, max_lr=1e-2))
    .agent(AdaptiveLRAgent(patience=3))
)
control_callback = build_lightning_callback(experiment.foreign_adapter())
checkpoint_callback = ModelCheckpoint(every_n_train_steps=20, save_top_k=-1)
trainer = pl.Trainer(callbacks=[control_callback, checkpoint_callback])
trainer.fit(model, train_dataloaders=train_loader)
```

By default, the callback reads scalar metrics from the `training_step` output
(a scalar loss or a mapping such as `{"loss": loss}`). Pass `metric_extractor`
to `build_lightning_callback` when the output is nested or does not expose the
primary metric directly. Keep Lightning's `max_steps` aligned with WeTrain's
goal.

For manual optimization with multiple optimizers (such as a GAN), Lightning's
`global_step` can advance once per optimizer update while the callback is invoked
once per batch. WeTrain observes at that batch boundary, validates that the step
increase does not exceed the configured optimizer count, and applies one shared
LR scale across all bound optimizer parameter groups while preserving their
relative LR ratios. The LR recorded in `TrainingState` is the first optimizer's
first parameter-group LR. Optimizers stepped multiple times per batch remain
unsupported because the callback cannot observe or intervene between those
updates.

If Lightning has configured LR schedulers, the adapter disables native LR
write-back unless a schedule-aware `LearningRateBinding` or
`adjust_learning_rate` write-back hook is supplied. This prevents a later
scheduler step from silently replacing the governed optimizer LR. Observation
and cooperative stop remain available.

For validation-driven control, set the Goal to the exact `val_*` key that the
module logs, such as `primary_metric="val_loss"`. The callback reads aggregated
`val_*` values from `trainer.callback_metrics` at Lightning's
`on_validation_end`, skips the pre-training sanity check, and runs the Agent
before the next native update. Governed LR changes are written to the bound
optimizer, and a reached goal sets `trainer.should_stop`. If the configured
`val_*` metric never appears, the callback records
`lightning_validation_metric_not_observed` and makes no validation-based Agent
decision. For distributed validation, log metrics with Lightning's appropriate
cross-rank synchronization (for example, `sync_dist=True`).

For joint recovery, resume with Lightning's native checkpoint through
`trainer.fit(..., ckpt_path="...")`, using the same WeTrain experiment name and
artifact directory. The callback publishes a matching WeTrain sidecar in
Lightning's checkpoint hooks and rejects a missing or mismatched sidecar before
training continues. Keep it before `ModelCheckpoint` so its observation for a
step is included in that step's saved sidecar. Lightning remains the owner of
model, optimizer, scheduler, and loop state; WeTrain restores only control-plane
state. See [Lightning checkpoint hooks](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.Callback.html)
and [native checkpoint resume](https://lightning.ai/docs/pytorch/stable/reference/common/checkpointing_basic).

The real-CPU tests compare no-intervention and Agent-controlled updates with
native references, check validation-driven LR and stop decisions against
manual native callbacks, exercise two manual optimizers at batch boundaries,
then split single-optimizer training at step 2 and resume to step 4. Model
parameters, optimizer momentum, LR trajectory, Agent state, and intervention
count match the corresponding references. See the
[Lightning native-control evidence](experiments/WeTrain_LIGHTNING_NATIVE_CONTROL_2026-11-14.md)
and [validation-control evidence](experiments/WeTrain_LIGHTNING_VALIDATION_CONTROL_2026-11-15.md).

### Keras 3

Install Keras separately from its selected backend, for example
`pip install -e '.[keras]'` plus the backend you intend to use. Keras owns
`Model.fit()`, optimizer updates and native checkpoints. The WeTrain callback
observes scalar batch logs and supports epoch-end `val_*` primary objectives,
writes back only an assignable scalar optimizer LR, and maps `should_stop` to
`model.stop_training`. When the goal uses a `val_*` metric, Agents decide at
validation boundaries and are skipped on train-batch boundaries. If the goal's
validation metric never appears, the callback records a diagnostic and makes no
validation-based Agent decisions. It requires
`steps_per_execution=1` so every native update reaches the control boundary;
batch callbacks during gradient accumulation are skipped while the public
optimizer update count remains unchanged, and decisions resume when an update
increments it. Known multi-replica strategies are rejected, and schedule-based
optimizer LR is observation-only because Keras computes it from the optimizer
iteration.
See Keras' [Callback API](https://keras.io/api/callbacks/base_callback/),
[callback guide](https://keras.io/guides/writing_your_own_callbacks/) and
[model training API](https://keras.io/api/models/model_training_apis/) for
`steps_per_execution` callback cadence, and
[optimizer schedules](https://keras.io/api/optimizers/learning_rate_schedules/)
for the schedule contract.

```python
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations import build_keras_callback

exp = (
    Experiment("keras-run")
    .optimizer("adam", learning_rate=1e-3)
    .goal(primary_metric="val_loss", direction="min", max_steps=100)
    .interventions(InterventionPolicy.learning_rate(max_calls=4, min_lr=1e-6, max_lr=1e-2))
    .agent(AdaptiveLRAgent(patience=3))
)
callback = build_keras_callback(exp.bridge())
model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    batch_size=32,
    epochs=10,
    callbacks=[callback],
)
```

The callback automatically restores a WeTrain sidecar when the native optimizer
starts at a nonzero iteration, then reapplies governed LR before the next native
update. Keras remains responsible for its model/optimizer checkpoint. Pair a
native save with `callback.adapter.publish_checkpoint(step=int(model.optimizer.iterations))`
after that save, and restore that exact sidecar after Keras has restored the
matching native checkpoint. Do not use a sidecar alone as a native checkpoint.

The JAX backend stores the current optimizer state outside the model variables
between batches. The callback invokes Keras' `jax_state_sync()` hook at the
one-step callback boundary before reading or writing the optimizer, so the next
native update consumes the governed LR. This introduces a state sync at each
observed update; JAX Keras state is not otherwise treated as a WeTrain-owned
loop.

The same callback has an additional single-GPU control check with the Keras
PyTorch backend: the model remains on CUDA, and its governed LR trajectory and
final weights match a hand-controlled native Keras reference. Task-family
controls also compare the LR trajectory and final weights against native Keras
references for image classification, causal next-token prediction,
vision/language fusion, box/class multi-output heads, and policy/value heads;
these synthetic checks pass on the PyTorch, JAX, and TensorFlow CPU backends.
This is a local single-device result; the backend CI jobs run on CPU, and no
multi-GPU or distributed claim is made.

Offline simulated callback coverage runs without Keras. The optional real CPU
integration tests use small models on Keras 3.15.1 with PyTorch 2.6.0, JAX
0.11.2, and TensorFlow 2.20.0 backends. They check observation equivalence, LR
write-back against hand-controlled Keras references, validation-metric LR
control at epoch boundaries, stop-step equivalence, paired native
checkpoint/WeTrain-sidecar resume, and five task-family control comparisons.
Together with the single PyTorch/CUDA check above, this covers
only the tested backend versions and single-device paths; it does not establish
multi-worker, distributed backend, or model-quality behavior. See the
[Keras control evidence note](experiments/WeTrain_KERAS3_CONTROL_2026-11-15.md).

### TRL SFTTrainer (offline)

Native TRL SFT uses the same HF callback protocol. Pass ``HoldLRScheduler`` so
default schedulers do not overwrite WeTrain LR mutations:

```python
from wetrain import Experiment, InterventionPolicy, StageMachineAgent
from wetrain.integrations import HoldLRScheduler, build_hf_trainer_callback

callback = build_hf_trainer_callback(exp.bridge(), optimizer=optimizer)
# trainer = SFTTrainer(..., callbacks=[callback], optimizers=(optimizer, HoldLRScheduler(optimizer)))
```

```bash
PYTHONPATH=src python3 examples/trl_sft_wetrain_demo.py --ab --max-steps 12
```

### Unsloth (TRL SFTTrainer)

Unsloth keeps the HuggingFace / TRL callback surface:

```python
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations import attach_unsloth_callback, build_unsloth_callback

exp = (
    Experiment("unsloth-wetrain")
    .optimizer("adamw", learning_rate=2e-4)
    .goal(primary_metric="loss", direction="min", max_steps=1000)
    .interventions(InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=20, min_lr=1e-6, max_lr=1e-2))
    .agent(AdaptiveLRAgent(patience=3))
)
callback = build_unsloth_callback(exp.bridge(), optimizer=optimizer)
# trainer = SFTTrainer(..., callbacks=[callback], optimizers=(optimizer, HoldLRScheduler(optimizer)))
# or: attach_unsloth_callback(trainer, callback)
```

```bash
PYTHONPATH=src python3 examples/unsloth_wetrain_demo.py
PYTHONPATH=src python3 examples/unsloth_wetrain_demo.py --real  # CUDA probe; skips on CPU/MPS
```

### ModelScope MS-Swift

Programmatic attach, or register into Swift's callback map:

```python
from wetrain.integrations import build_ms_swift_callback, register_ms_swift_callback

callback = build_ms_swift_callback(exp.bridge(), optimizer=optimizer)
# trainer.add_callback(callback)

# Optional (requires ms-swift + transformers):
# register_ms_swift_callback(exp.bridge())
# then: swift sft ... --callbacks wetrain
```

```bash
PYTHONPATH=src python3 examples/ms_swift_wetrain_demo.py
PYTHONPATH=src python3 examples/ms_swift_wetrain_demo.py --register  # needs ms-swift
```

Both programmatic and registry callbacks publish/restore the exact WeTrain
sidecar around MS-Swift's native `global_step` checkpoint lifecycle. The
registry class is tested through Transformers' callback protocol; the optional
MS-Swift package and its CLI runtime are not installed in the verification
environment. Native Unsloth / Swift checkpoints remain the recovery source of
truth.

### DeepSpeed (bridge mode)

```python
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations import ForeignTrainerAdapter

exp = (
    Experiment("deepspeed-run")
    .optimizer("adamw", learning_rate=1e-4)
    .goal(primary_metric="loss", direction="min", max_steps=5000)
    .interventions(InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=50, min_lr=1e-7, max_lr=1e-3))
    .agent(AdaptiveLRAgent(patience=5))
)
adapter = ForeignTrainerAdapter(bridge=exp.bridge())

for step, batch in enumerate(dataloader, start=1):
    outputs = model_engine(batch)
    loss = outputs.loss
    model_engine.backward(loss)
    model_engine.step()
    result = adapter.report_step(
        {"loss": float(loss.detach())},
        step=step,
        learning_rate=float(model_engine.get_lr()[0]),
        framework="deepspeed",
    )
    if result.should_stop:
        break
    # If AdaptiveLR changed graph LR, push it back when the engine allows:
    # model_engine.set_lr(adapter.current_learning_rate())
```

---

## Quick Reference: New APIs Summary

| Component | Class/Function | Purpose |
|-----------|---------------|---------|
| Architecture Resolver | `ArchitectureResolver.register_model()` | Register custom model extractor |
| Torch execution specs | `TorchModelCodecRegistry.register()` | Rebuild a custom PyTorch model from JSON config in spawned workers |
| Architecture Resolver | `ArchitectureResolver.register_loss()` | Register custom loss extractor |
| Architecture Resolver | `ArchitectureResolver.extract_model_kwargs()` | Route-table model extraction |
| Architecture Resolver | `ArchitectureResolver.extract_loss_kwargs()` | Route-table loss extraction |
| Auxiliary Losses | `AuxiliaryLossProvider` (Protocol) | Module protocol for aux losses |
| Auxiliary Losses | `AuxiliaryLossAggregator` | Collect & weight aux losses |
| Auxiliary Losses | `has_auxiliary_losses()` | Check if model has providers |
| Auxiliary Losses | `collect_auxiliary_losses()` | Convenience wrapper |
| Execution Config | `FSDPConfig` | Configure FSDP sharding |
| Execution Config | `GradientCheckpointingConfig` | Configure gradient checkpointing |
| Execution Config | `ExecutionConfig.effective_backend()` | Resolve NCCL/Gloo |
| Distributed | `ExecutionConfig(mode="fsdp")` | Enable FSDP mode |
| Distributed | `ExecutionConfig(ddp_backend="nccl")` | Enable NCCL backend |

## Decorator lifecycle contracts

`@autotrain` calls the decorated builder **once per candidate**, including adaptive
candidates. Return a fresh `(model, dataloader, loss_fn)` bundle on each call;
model parameters and loader/loss state must not be shared between trials. The
builder owns initialization and RNG policy. For comparable starts, load the same
initial weights and explicitly seed each loader; the decorator does not reset
process-wide random state. Use `run_torch_autotrain` directly when separate
factories are more appropriate.

`@observe` rejects calls before invoking user code when its bridge is already
stopped, finished, or awaiting recovery from a failed checkpoint restore. A valid
step that reaches its goal still executes once and raises the existing
`RuntimeError("WeTrain stop signal: ...")` afterward. Callers must leave the loop
on that signal; retrying a terminal call cannot execute another training step.

## LLM request and response boundaries

`LLMAdvisorAgent.min_call_interval` is a cooldown measured from completion of a
request batch, whether the response is valid, requests no action, is rejected,
or the batch exhausts its retries. Retries inside that batch use
`retry_base_delay` exponential backoff. Token usage remains a response-length
estimate, not an exact provider billing limit.

The constructor validates its configuration before training starts:
`trigger_every_steps` must be a positive integer; learning-rate and difficulty
bounds must be finite, positive, and ordered; `max_retries` must be an integer;
and `token_budget` must be a non-negative integer or `None`. Retry and cooldown
delays must be finite; negative retry counts and delays are clamped to zero for
compatibility. Passing a non-`None` `client` always uses that client, even when
it is falsey.

An optional `payload` must be a JSON object. Nested fields take precedence over
flat fields even when their value is invalid: invalid nested values are rejected
rather than replaced with flat values. Advice still passes the action allowlist,
numeric checks and the runtime's `InterventionPolicy` before any mutation.

## Execution spec fidelity

New model state entries contain tensor dtype, shape and values. Reconstruction
restores each parameter/buffer's dtype before copying state, preserving float64
precision, mixed-dtype modules and integer buffers. Legacy list-valued model
state remains readable with its historical float32 interpretation.

Dataset export reads sampling intent from the sampler, not a nonexistent
`DataLoader.shuffle` attribute. Supported sampling policies are sequential,
full-dataset random sampling without replacement, and the default distributed
sampler (`seed=0`, `drop_last=False`); distributed rank/world-size remain owned
by `ExecutionConfig`. Other sampler policies raise a descriptive error instead
of silently becoming sequential. The loader's separate `drop_last` batch-tail
setting is preserved. Worker count, pin-memory, timeout, prefetch, persistent
worker and in-order settings are preserved. Custom batch samplers, `collate_fn`,
`worker_init_fn`, multiprocessing contexts, and explicit DataLoader/sampler
generators are rejected because the spec does not yet encode those behaviors.
RNG state is not serialized, so a random sampler does not promise an identical
permutation after reconstruction.

Custom external map-style datasets can use `TorchDatasetCodecRegistry`. The
codec configuration should identify an immutable source, such as a manifest
path plus dataset revision. The spec stores that JSON configuration and the
expected length, not the sample contents; each worker rebuilds the exact
registered Dataset type and checks its configuration and length. This keeps
large or file-backed datasets out of JSON specs. `IterableDataset` is not
supported by execution specs; direct Managed Torch runs and Foreign Bridge
integrations remain available for loaders outside the spec contract.

## Managed learning rates and shared checkpoint storage

Managed Torch training preserves optimizer parameter-group learning-rate ratios.
A control-plane LR is the first group's reference value; an actual change scales
the other groups using the shared LR helper. With no change, native group values
are left untouched, including values produced by a scheduler.

Managed `ReduceLROnPlateau` steps with the current training loss after each
optimizer update. Its metric is averaged across active distributed ranks even
when ordinary metric synchronization is disabled, so scheduler state and LR stay
consistent. Non-finite losses do not advance the scheduler. Managed Torch does
not own a validation loop; use an external framework bridge when the scheduler
must monitor a validation metric.

`TorchExperiment` scopes shared-storage checkpoints under
`<experiment-name>/checkpoints/`, matching `Experiment`. Automatic resume rejects
an explicitly different experiment identity before loading native weights.
Legacy unscoped shared-storage checkpoints are not searched as a fallback; migrate
the verified experiment's JSON and referenced weight files into its namespace
before resuming. Local artifact directories remain unchanged. Reusing a name
still means reusing the same experiment; simultaneous writers to that name are
not supported by this change.

## Terminal error telemetry and event-stream cancellation

An error reported after a Bridge has stopped or finished is still logged and
sent to error callbacks, but it does not change the lifecycle status or invoke
automatic recovery agents. `can_recover=True` on an error observation is not a
resume command. Active-run errors retain their existing recovery-agent path.

Event-stream unsubscribe/stop cancels pending delivery without waiting for queue
capacity or holding the stream lock while joining threads. A running callback may
finish; callbacks can unsubscribe themselves or stop the stream. Cancellation
discards queued events rather than flushing them. `stop()` retains subscriptions;
`start()` creates delivery workers on fresh queues. Events published while stopped
are not buffered. Subscribing while stopped waits for `start()`. External callers
wait at most five seconds per active callback thread; arbitrary callback code
cannot be forcibly terminated by the stream.

## Delayed approvals with composite agents

`CompositeAgent` binds each decision to a child index path, including nested
composites. Later observations, a different winning child, or a no-op decision
do not change the executor of a pending approval. REST review responses expose
`execution_path` and an opaque `agent_ref` for the exact runtime instance; the
approval endpoint uses the stored identity/path and rechecks current intervention
policy. Duplicate display names remain valid, while legacy requests without an
instance reference fail with HTTP 409 if the name is ambiguous. A missing
composite cannot fall back to the remote operator executor. Review payloads are
deep snapshots, so later changes to a child's payload do not edit an existing
approval.

Keep the original decision's path when transporting it. Primary-rank decision
broadcasts carry the path, allowing replicas to apply without locally running
`decide()`. Matching agent topology on every rank is still required. A composite's
children are fixed at construction; reject outstanding reviews before replacing
it. Legacy composite commands without a path fail explicitly. Automatic approval
expiry remains a separate work item.

`ChainedAgent` snapshots its full child commands and uses the same routed-leaf
execution path. Each child is individually reviewed, budgeted and counted,
including lifecycle actions such as `stop_training`. A later decision cannot
overwrite an older pending batch. Pending REST reviews contain actual child
actions and paths; approving LR does not approve a sibling stop request.

Children execute in order with independent outcomes. A denied child leaves prior
successes intact, and later independent children may still run. A reversible
failure rolls back that child only. A new stop/failure transition cancels the
remaining children with an audit event. Replicas receive only successful leaves,
including when a batch partially succeeds. Do not call `chain.apply` with an
opaque batch; route through the orchestrator. `chained` alone in an auto-approve
set grants no child approval. Chain topology is fixed, like Composite topology.

Sandbox previews now list and budget actual child decisions with their paths;
this does not solve the separate preview/real-agent state isolation issue.

## Framework-neutral native control bindings and capabilities

An external loop can bind native LR storage without a PyTorch optimizer:

```python
from wetrain import Experiment, InterventionPolicy, LearningRateBinding, WarmupLRAgent

native = {"learning_rate": 0.1}
binding = LearningRateBinding(
    read=lambda: native["learning_rate"],
    write=lambda value: native.update(learning_rate=value),
    target="my_training_loop.learning_rate",
)
adapter = (
    Experiment("my-loop")
    .optimizer("external", learning_rate=0.1)
    .goal(max_steps=100)
    .interventions(InterventionPolicy.learning_rate(max_calls=5, min_lr=1e-6, max_lr=0.2))
    .agent(WarmupLRAgent(warmup_steps=5, target_lr=0.05))
    .foreign_adapter(learning_rate_binding=binding)
)
print(adapter.capabilities().to_dict())
# Your loop must consume native["learning_rate"] for the next update, report each
# completed step, and honor result.should_stop. The framework owns recovery.
```

The complete [framework-neutral scalar SGD example](../examples/framework_neutral_training.py)
performs real analytic gradient updates with no ML dependencies and compares
uncontrolled and agent-controlled trajectories. Run it with
`PYTHONPATH=src python -S examples/framework_neutral_training.py --root /tmp/wetrain-scalar`.
It verifies the extension mechanism, not TensorFlow/JAX support or training gains
across all tasks. The agent intentionally changes LR; a different trajectory is
not by itself evidence of better convergence.

Capability profiles are available before `decide()` in
`state.diagnostics["backend_capabilities"]`. They describe native targets and
execution ownership separately from intervention policy. With no optimizer,
binding or LR hook, the adapter remains useful for observation/stop/reporting,
but LR proposals are rejected before approval or accounting. Binding a native
optimizer later (as callback integrations do) refreshes the profile automatically.
`apply_learning_rate=False` disables only native LR write-back, including LR
hooks. Independently bound non-LR actions remain available when their native
targets and write-back hooks are configured; intervention policy and capability
checks still govern each action.

Each profile also declares `observed_fields`, a `write_point` for supported
mutations, `stop_contract`, and `recovery_contract`. Schema-v1 profiles remain
loadable; unspecified contract terms are exposed as
`state.diagnostics["backend_contract_issues"]`. A third-party backend should make
its integration test call `capabilities.require_complete_contract()`, then add
two behavioral checks for each advertised training mutation: an uncontrolled
native-reference run that remains equivalent, and a governed intervention whose
requested value is consumed at the declared write point. The completeness check
validates metadata only; it does not replace those real-loop comparisons. The
dependency-free `wetrain.testing.assert_backend_update_contract()` helper runs
four fresh scenarios (native baseline, observe-only, manual native control and
Agent control) and compares model/optimizer state plus the consumed control
trajectory. It also requires the manual control run to change model state,
optimizer state, or training trajectory relative to baseline, so a workload that
only reports a new value without responding to it cannot pass. Provide a
framework-specific comparator that returns a boolean; the full call
contract is in the [API reference](API_REFERENCE.md#backend-capabilities-and-external-native-control-bindings).
The dependency-free [framework-neutral scalar-SGD example](../examples/framework_neutral_training.py)
runs all four update scenarios through this gate with `python -S`; it also checks
Agent stop propagation against a native patience policy and compares uninterrupted
training with a run resumed from a JSON native checkpoint plus WeTrain sidecar.
These checks validate the public loop and recovery interfaces on a minimal Python
backend. They do not replace framework-specific checkpoint and stop tests. Use the
example as a starting point for checking a new native loop without adding framework
code to WeTrain.
For `ForeignTrainerAdapter`, native write-back runs synchronously inside
`report_step()` and is complete before the call returns. The declared `write_point`
describes the native effect boundary separately: `adjust_data_weights` uses
`first_native_sampler_draw_after_write_prefetch_dependent`, because a framework
may have already queued sampler draws. Its readback alone does not prove that
the next optimizer update used the new weights.
`wetrain.testing.assert_backend_stop_contract()` separately compares a native
stop reference and Agent-controlled integration. Each returns
`BackendStopEvidence` with its native training evidence and one-based stop signal
steps; the helper checks that each loop signals at the expected step, performs
exactly that many native updates, and reaches an equivalent training state. This
verifies cooperative stop propagation. Native checkpoint/sidecar recovery still
uses framework-owned save/load APIs, but can share the same final-equivalence gate
through `wetrain.testing.assert_backend_recovery_contract()`. Return
`BackendRecoveryEvidence` from both the uninterrupted and interrupted/resumed
scenarios with full-run training evidence, final Agent/governance snapshots, the
exact resume step, and verified native-checkpoint/sidecar load flags. The helper
compares final model and optimizer state, trajectory, consumed controls, and
control-plane state; each framework still implements its native save/load steps.
The stop check is exercised by real PyTorch Foreign Bridge, Hugging Face Trainer
CPU and two-rank Gloo runs, Ultralytics YOLO CPU/CUDA runs, and PyTorch Lightning
CPU/CUDA runs. The recovery check is exercised by real PyTorch Foreign Bridge,
Hugging Face Trainer CPU, and PyTorch Lightning CPU/CUDA resume comparisons. A
separate real Ultralytics YOLO CPU test pairs its framework checkpoint and
WeTrain sidecar, then compares resume with a manual native LR reference from the
same checkpoint; it does not claim uninterrupted-run equivalence for YOLO's
native EMA checkpoint semantics.
The helper is exercised by real CPU/CUDA update comparisons for Hugging Face
Trainer, Ultralytics YOLO, and PyTorch Lightning. Lightning's comparison also
covers three initial-model seeds in
`tests/integration/test_lightning_control_e2e.py`. These tests use small local
synthetic data and do not claim large-model quality or general task benefits.
The current executable task-family reference covers nine small CPU PyTorch
objectives, including a GAN with separate generator and discriminator
optimizers, and records its limits in the
[task-family evidence note](experiments/WeTrain_TASK_FAMILY_CONTROL_MATRIX_2026-11-14.md).

For non-LR scalar controls, use `NativeControlBinding` to provide native
read/write/readback without writing a framework-specific WeTrain adapter:

```python
from wetrain import (
    Experiment,
    GradientClipAgent,
    InterventionPolicy,
    InterventionRule,
    NativeControlBinding,
    NumericLimit,
)

native = {"max_grad_norm": None}
clip_binding = NativeControlBinding(
    action="adjust_max_grad_norm",
    read=lambda: native["max_grad_norm"],
    write=lambda value: native.update(max_grad_norm=value),
    target="my_trainer.max_grad_norm",
)
clip_exp = (
    Experiment("my-native-loop")
    .optimizer("external", learning_rate=1e-3)
    .goal(primary_metric="loss", direction="min", max_steps=100)
    .interventions(
        InterventionPolicy(
            {"adjust_max_grad_norm": InterventionRule(
                max_calls=1,
                numeric_limits={"max_grad_norm": NumericLimit(min_value=0.0, max_value=10.0)},
            )}
        )
    )
    .agent(GradientClipAgent(max_norm=1.0, trigger_norm=1.0))
)
adapter = clip_exp.foreign_adapter(
    control_bindings={"adjust_max_grad_norm": clip_binding},
)

for step, batch in enumerate(loader, start=1):
    loss, gradient_norm = train_one_native_step(batch, max_grad_norm=native["max_grad_norm"])
    result = adapter.report_step({"loss": loss, "gradient_norm": gradient_norm}, step=step)
    if result.should_stop:
        break
```

Supported scalar actions are `adjust_max_grad_norm`, `adjust_kl_coefficient`,
`adjust_entropy_coefficient`, `adjust_scheduler_gamma`, `set_data_curriculum`
and `set_hard_sample_weight`. The live native value is included in structured
optimization/data state. WeTrain verifies readback before acknowledging a
write; the external loop must consume the new value at its native update
boundary. `tests/integration/test_foreign_native_control_binding.py` compares a
governed next-step update with its reference trajectory. This verifies the
binding contract, not every framework's behavior or model quality.

Write-only hooks retain their explicit contract and are labeled `declared`;
prefer a read/write binding for LR so a no-op writer is detected before checkpoint
publication. Numeric values must be finite and non-negative. On failed readback
or write, recover the framework first and reconstruct the adapter. A capability
declaration is neither a policy grant nor a sandbox for arbitrary callback code.

The foreign profile is part of collective write-back agreement, so ranks must
bind matching targets and allowed actions. Native model/optimizer replacement
and framework checkpoint restore remain outside this adapter's contract.

## JAX / Optax: framework-owned JIT loop

Install the optional extra with `pip install -e '.[jax]'`. Core imports do not
load JAX, Optax or PyTorch. Run the real offline regression demo with:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=src python examples/optax_wetrain_demo.py --optimizer sgd
JAX_PLATFORMS=cpu PYTHONPATH=src python examples/optax_wetrain_demo.py --optimizer adamw
```

`OptaxLoopAdapter` reuses the foreign governance and LR readback protocol. The
native loop publishes its newly returned optimizer state before reporting a
step, then passes the possibly replaced state into the next JIT update:

```python
import optax
from wetrain import Experiment, InterventionPolicy, JaxDistributedCollective, WarmupLRAgent
from wetrain.integrations import OptaxLoopAdapter

# params and native_step(params, optimizer_state) belong to your JAX program.
# native_step must use this tx and return (params, optimizer_state, loss).
tx = optax.inject_hyperparams(optax.adamw)(learning_rate=0.001)
live = {"state": tx.init(params)}
exp = (Experiment("jax-run").optimizer("optax", learning_rate=0.001)
       .goal(max_steps=100)
       .interventions(InterventionPolicy.learning_rate(max_calls=1))
       .agent(WarmupLRAgent(warmup_steps=1, target_lr=0.0005)))
adapter = OptaxLoopAdapter(
    exp.bridge(), get_optimizer_state=lambda: live["state"],
    set_optimizer_state=lambda value: live.update(state=value),
)
for step in range(1, 101):
    params, live["state"], loss = native_step(params, live["state"])
    result = adapter.report_step({"loss": float(loss)}, step=step)
    if result.should_stop:
        break
adapter.finish()
```

For a multi-process JAX program, initialize JAX distributed on every process
before creating devices or arrays, then inject the matching control collective
on every rank:

```python
import jax
from wetrain import JaxDistributedCollective
from wetrain.integrations import OptaxLoopAdapter

jax.distributed.initialize(...)  # same coordinator; unique process_id per rank
control_collective = JaxDistributedCollective()
adapter = OptaxLoopAdapter(
    exp.bridge(),
    get_optimizer_state=lambda: live["state"],
    set_optimizer_state=lambda value: live.update(state=value),
    distributed_collective=control_collective,
)
```

Every process must call `report_step()` in the same order with compatible
configuration. WeTrain uses JAX collectives only for its small, trusted control
objects (rank observations, decisions, governance and stop state); JAX remains
responsible for model/data sharding, gradient and optimizer execution, and
native checkpointing. The adapter verifies that the injected collective's
rank and world size match the initialized JAX process group. The collective
uses Python pickle for control payloads, so every rank must belong to a trusted
process group; the default payload limit is 64 MiB and can be changed with
`JaxDistributedCollective(max_payload_bytes=...)`.
If one rank supplies an unpicklable control object, the collective reports the
serialization failure to all ranks before the adapter advances; the CPU
two-process regression verifies that the ranks can enter the next collective
after handling that shared error. Process loss and network/backend failures
still rely on JAX's distributed process-group timeout and launcher recovery.

The getter/setter must expose **live** native state. A closure over the initial
state, or a loop that ignores the replacement, is incorrect. State replacement
preserves optimizer moments, step counts, other hyperparameters and their
schedule state. LR dtype and device placement are preserved. A no-op setter
fails readback and blocks checkpoint publication; a subsequent report is refused
until framework recovery and adapter reconstruction.

Supported contract: single- or multi-process JAX with an explicit matching
`JaxDistributedCollective` for multi-process control, one addressable device for
the LR scalar on each process, an outer `optax.inject_hyperparams` state, and an
unscheduled float32/float64 LR. We reject scheduled LR because Optax recomputes
it during the next update; see the
[official injection contract](https://optax.readthedocs.io/en/latest/api/generated/optax.schedules.inject_hyperparams.html).
Other hyperparameters may retain schedules. For low-precision model parameters,
set `hyperparam_dtype=jax.numpy.float32` when constructing the injected transform.
Vector LR and multiple local LR shards per process are unsupported. If JAX
represents its scalar optimizer hyperparameter as a globally replicated array,
the adapter reads and writes the single local scalar shard on each process;
distributed observation verifies that rank-local LR values agree. Nested
transforms and multiple optimizers require an explicit caller-owned state
getter/setter; the adapter does not discover or select a nested optimizer
automatically. Callbacks run on the host **outside** JIT. The adapter does not
adopt Torch distributed groups; JAX multi-process runs must inject the JAX
collective explicitly.

Use `apply_learning_rate=False` to observe a compatible optimizer LR without
writing it back. This flag gates LR actions only; separately bound non-LR
controls remain governed by their own capabilities. For a read-only scheduled
optimizer, use the generic foreign adapter without a binding and report the
observed LR explicitly. Native persistence and reconstruction of Optax
parameters/moments remain the caller's responsibility; WeTrain sidecars restore
the control-plane state and replay governed native controls after the framework
restores its checkpoint. A two-process CPU/JIT regression uses two independent
spawned process pairs: the first saves per-process native JAX shards before the
LR mutation and publishes the post-mutation sidecar, then shuts down its JAX
process group and exits. A second pair starts a fresh coordinator, restores the
native shards and sidecar, and compares the resumed next update, Agent state
and governance with uninterrupted training. This verifies the joint protocol
across process restart, not a generic JAX checkpoint serializer or
cross-host/GPU recovery.

Real CPU/JIT validation uses JAX 0.11.2 / Optax 0.2.8 with momentum SGD and AdamW:
no-Agent parameters and full optimizer-state leaves equal the unwrapped native
loop; governed changes equal a manually controlled native reference on every
step; zero budget prevents changes; callers honor `should_stop`. The stop demo
uses a separately named synthetic plateau metric alongside real regression loss.
These are integration correctness checks, not claims of improved model quality
or GPU/multi-host production readiness. An optional two-process CPU/JIT test
also exercises JAX object collectives, including shared failure agreement for
unpicklable and over-limit all-gather/broadcast payloads followed by a successful
collective, and rejects rank-local payload-limit or broadcast-source drift before
payload transfer; it also checks governed LR synchronization and native Optax
update equivalence. It does not establish multi-host networking, GPU, throughput or
fault-tolerance support. A separate optional CI job exercises
this path; no heavy ML framework is added to the core dependencies.

## Managed Torch loss reduction and sample weighting

This contract applies when `TorchExperiment` owns the loop. Foreign frameworks
continue to compute their own loss. The default strategy obtains unreduced loss
from the supplied criterion and restores its `reduction` setting even on failure.
It retains token/spatial axes until final scalar reduction:

| Criterion / configured reduction | Scalar objective |
| --- | --- |
| Index-target CrossEntropyLoss / NLLLoss, `mean` | Weighted loss sum divided by valid target count, or valid target class-weight mass when class weights are supplied |
| Probability-target CrossEntropyLoss, `mean` | Weighted loss sum divided by number of output positions; target probabilities remain floating point |
| Elementwise criteria such as MSE / L1 / BCE, `mean` | Weighted element mean |
| `sum` | Weighted sum over all loss elements |
| KLDivLoss `batchmean` | Weighted sum divided by batch size |
| `none` | Historical weighted element mean, so a managed step has a scalar objective |

Here “weighted” means each example's unreduced losses are multiplied by the
runtime's detached sample weight. Sample weights **do not alter the native
normalization denominator**: multiplying every sample weight by two doubles the
objective and gradients. They are distinct from a criterion's class weights.
For class-index targets, ignored positions do not contribute to the mean
normalizer. This follows the native [CE](https://docs.pytorch.org/docs/2.10/generated/torch.nn.CrossEntropyLoss.html)
and [NLL](https://docs.pytorch.org/docs/2.10/generated/torch.nn.NLLLoss.html)
definitions; probability-target CE uses a different denominator. Label smoothing
and class weights remain handled by the supplied criterion's forward method.

Hardness and `sample_weight_fn(predictions, targets, per_sample_loss)` keep their
existing meaning: each example's raw unreduced loss is averaged over its remaining
axes for the hardness signal. The callback receives detached tensors. All-ignored
examples have zero raw hardness. A task that wants a valid-token-normalized
hardness signal can supply its own strategy or weighting callback.

`ReducingLossStrategy`, exported from `wetrain`, extends `LossStrategy` with:

```python
def reduce_loss(self, loss_fn, predictions, targets, losses, sample_weights):
    # losses is the original output of per_sample_loss, including token/spatial axes.
    # Return one differentiable scalar Tensor using your task's normalization.
    ...
```

The runtime calls this optional method after selecting sample weights and before
adding auxiliary losses. It rejects a non-scalar/non-Tensor result. Existing
strategies that only implement `per_sample_loss`, including `CallableLossStrategy`,
retain `(per_sample_loss_reduced_to_batch * sample_weights).mean()`; their output
is not reinterpreted using the default criterion's normalization. Opaque scalar
criteria retain their scalar multiplied by the mean sample weight; they do not
provide meaningful per-example hardness. Custom objectives with nonstandard
normalization or axis order must implement the reducer explicitly.

Compatibility changes: default `sum` and KL `batchmean` are now honored; default
CE/NLL `mean` now preserves native ignored-target/class-weight denominators.
Soft-label CE is no longer coerced to integers; index targets must satisfy the
native dtype contract. Default `none` retains its previous scalarization. When
mean normalization is zero and all sample weights are one, the native criterion
is invoked to preserve its undefined-loss/gradient behavior (e.g. all-ignored CE
returns NaN loss with zero gradients). Non-unit sample weighting with zero native
normalization is explicitly rejected. This does not add automatic invalid-loss
recovery or declare that an all-ignored batch is a useful training objective.

CPU reference tests cover loss, gradients and optimizer updates for classification,
dense labels, soft labels, padding changes, class weights, label smoothing, sample
weighting, sums, KL batchmean, custom reducers and CPU bfloat16 autocast. End-to-end
Agent tests compare three batches with different padding ratios against native SGD
and AdamW, both with a zero budget and with one governed hard-sample intervention.
These tests do not establish global-token normalization across distributed ranks.

## Parameter and gradient norm telemetry

Managed Torch computes local L2 norms from detached parameter/gradient tensors.
Reduced floating-point storage (including fp16/bfloat16) is promoted to float32
before reduction; float64 is retained. Real and imaginary components are scaled
before accumulation, and component norms are combined with stable `hypot` in
Python. This avoids false overflow/underflow from squaring the original dtype,
including when the final norm exceeds float32 but fits in a Python float.

Sparse tensors are converted to COO storage and duplicate coordinates are summed
**after scaling**, without creating a dense tensor. The original parameters,
gradients, dtypes and sparse layout remain unchanged. An absent gradient or empty
collection contributes zero. Input NaNs remain NaN and input infinities remain
non-finite; telemetry does not sanitize an unhealthy training state into zero.

The same post-update parameter norm is reused in metrics and optimization state.
`parameter_update_magnitude` retains its existing meaning: the absolute change in
parameter norm, not the norm of the update vector. Distributed metric syncing
retains its existing policy; these local norms do not add a global norm protocol
for sharded parameters.

CPU tests cover finite large/small values, mixed dtypes, complex components,
non-finite values, COO/compressed sparse storage and real sparse Embedding SGD.
Real fp16/bfloat16 training with `GradientHealthAgent` verifies both a healthy
large finite gradient and a threshold violation against native updates. Float8
storage tests exercise telemetry conversion only; they do not establish float8
training support. GPU/NCCL/FSDP norm behavior and performance require separate
validation.

### Managed Torch gradient clipping

`GradientClipAgent` observes the pre-clip `gradient_norm` and can request a
threshold once it exceeds `trigger_norm`. The governed mutation updates
`max_grad_norm`; the next Managed Torch step scales dense or sparse gradients to
the global threshold after backward and before `optimizer.step()`.
The step reports both `gradient_norm` (before clipping) and
`gradient_norm_after_clip`. Configure an action budget explicitly:

```python
from wetrain import GradientClipAgent, InterventionPolicy, InterventionRule

exp.torch(...)
exp.interventions(
    InterventionPolicy({"adjust_max_grad_norm": InterventionRule(max_calls=1)})
)
exp.agent(GradientClipAgent(max_norm=1.0, trigger_norm=1.0))
```

Alternatively, `.torch(max_grad_norm=1.0)` enables a fixed initial threshold.
The threshold is stored in the native Torch sidecar and exported execution spec.
This implementation is restricted to single-process, non-sharded Managed Torch;
multi-rank, FSDP and DeepSpeed paths reject the action. The current native-update
equivalence test is CPU-only. It does not promise that clipping improves a task's
final quality, and it does not control framework-owned Foreign training loops.

## Managed native checkpoint recovery

Managed Torch sidecars carry a versioned native contract in addition to tensor
state: optimizer class/defaults, parameter groups mapped by ordered model names,
scheduler class/configuration, LoRA rank/alpha, parameter aliases and trainable
flags. Restore checks architecture, state keys, shape and dtype before applying
weights. It reconstructs SGD/Adam/AdamW and StepLR/CosineAnnealingLR, including a
switch from the optimizer initially passed to `.torch(...)`. It can inject,
replace or remove non-root Linear LoRA modules and restore freezing. LoRA tensors
inherit the base Linear's device and dtype. The existing root model is retained;
the current optimizer/scheduler must be read from `exp.torch_adapter.components`
after recovery because those objects are replaced.

The caller supplies the original architecture, matching dtype, criterion and
dataloader. Tied parameters must have matching aliases. Unknown types fail before
native publication unless explicitly configured through the trusted
[`checkpoint_factories` API](API_REFERENCE.md#torchexperiment). No arbitrary class
is imported from a checkpoint. Factories apply to recovery only; they do not add
new governed actions or custom optimizer/scheduler rebuild support.

To resume the next data item rather than restart the current iterator, pass a
`DataStateProvider` with the Managed Torch components. The provider must validate
saved state without mutation before native weights are loaded, then apply it
before WeTrain rebuilds the loader iterator:

```python
from typing import Any
from wetrain import DataStateProvider

class MyDataState(DataStateProvider):
    def state_dict(self) -> dict[str, Any]:
        return {"dataset_id": self.dataset_id, "cursor": self.cursor}

    def validate_state_dict(self, state: dict[str, Any]) -> None:
        if state["dataset_id"] != self.dataset_id:
            raise ValueError("checkpoint belongs to a different dataset")
        if type(state["cursor"]) is not int or state["cursor"] < 0:
            raise ValueError("invalid data cursor")

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.validate_state_dict(state)
        self.cursor = int(state["cursor"])

exp.torch(..., data_state_provider=my_data_state, capture_rng_state=True)
```

Provider state must be a JSON-native dictionary. The provider must validate the
dataset/sampler identity and restore every source-side cursor or RNG needed to
produce the next item. Checkpoint state is loaded before WeTrain rebuilds the
DataLoader iterator; missing or unexpected provider state fails before model
weights are changed, and `validate_state_dict` checks provider-specific
compatibility without mutation. A failure inside `load_state_dict` after this
preflight still latches the runtime's checkpoint-restore failure gate. Provider
recovery requires `DataLoader(num_workers=0)`, which avoids uncheckpointed
prefetch and worker RNG. In DDP, WeTrain gathers one provider snapshot per rank
and restores the snapshot for the current rank; every rank must use a matching
provider and participate with the same process-group size. This path is covered
by two-rank CPU Gloo tests, including equality of the next consumed sample and
next optimizer update against uninterrupted DDP training, plus synchronized
rejection when one rank's provider or RNG state is invalid before model mutation.
`RuntimeCore` also synchronizes each rank's optional `checkpoint_ready()` result
before export; any rank may defer the checkpoint for all ranks, while a readiness
exception fails the checkpoint on all ranks before weight export.
The async Agent worker safety check in `save_checkpoint()` uses the same
all-rank preflight, so a rank-local exception is reported everywhere before
checkpoint export begins.
Checkpoint export also synchronizes rank-local native-state preparation before
the data/RNG collectives, then synchronizes writer serialization and path
persistence results. `RuntimeCore` coordinates rank-zero publication to
`CheckpointManager`; active distributed backends must satisfy the public
`DistributedCheckpointCoordinator` protocol and implement
`coordinate_checkpoint_readiness(success)` so commit failures reach every rank.
CPU Gloo fault injection verifies that model-snapshot, writer-serialization,
writer-file, and manager-publication errors reach every rank instead of leaving
peers in a collective or allowing them to continue as if the save worked.
FSDP and DeepSpeed
rank-local provider state are not supported. A restricted multi-worker option
is available by setting `replay_worker_rng_state=True` in `.torch(...)`. It
requires the provider above, `capture_rng_state=True`, a finite map-style dataset,
`num_workers>0`, `persistent_workers=False`, `in_order=True`, and an explicit CPU
`DataLoader.generator`. The runtime skips intermediate checkpoint writes and
publishes one only after the final batch of a loader epoch; if training stops
mid-epoch, the latest checkpoint remains at the previous boundary (or no
checkpoint exists if no epoch has completed).

For dataset or sampler RNG objects in the single-process provider path, the
public `GeneratorStateBundle` helper stores named `random.Random`,
`numpy.random.Generator`, and `torch.Generator` states in a versioned JSON-native
mapping. Include `bundle.state_dict()` in the provider's state, call
`bundle.validate_state_dict(...)` during preflight, and call
`bundle.load_state_dict(...)` when restoring. The provider must still store and
validate dataset identity and sampler/source position. Generator names, kinds,
NumPy bit-generator types, and Torch generator devices must match the configured
objects. The helper captures only the instances given to it; it cannot access
generator copies created inside DataLoader workers.

This option saves the loader generator state and sampler epoch, then creates
fresh workers on restore. PyTorch uses the loader generator for both random
sampling and worker base seeds ([DataLoader documentation](https://docs.pytorch.org/docs/stable/data.html));
the exact replay test covers Python, NumPy legacy-global, and Torch RNG in one
or two spawn workers. The dataset and `worker_init_fn` must derive randomness
from those standard worker RNGs and must not depend on uncheckpointed mutable
worker-local state or independent per-worker generators. The provider remains
responsible for dataset identity and user-owned sampler/source state; it cannot
inspect worker-local objects. This does not support `IterableDataset`,
persistent workers, out-of-order loading, mid-epoch recovery, or multi-process
training.

For stochastic model operations such as dropout, also set
`capture_rng_state=True` in `.torch(...)`. Managed Torch checkpoints then store
the process CPU RNG, Python's global RNG, NumPy's global RNG when NumPy is
installed, and on CUDA the configured device RNG; restore applies them after
rebuilding the DataLoader iterator so iterator initialization cannot shift the
model's next random draw. Single-process capture supports CPU and CUDA. In DDP
it records rank-local Python/NumPy/Torch state and restores the
matching rank entry; all ranks must participate with the same process-group
size. Two-rank CPU Gloo resume with a model consuming Python, NumPy, and Torch
randomness matches the uninterrupted next update. DDP GPU/NCCL replay is not
verified. It does not capture independent generators such as `random.Random`,
`numpy.random.Generator`, or explicit `torch.Generator` instances. Worker-local
RNG is recoverable only under the restricted epoch-boundary option above.
For single-process datasets and samplers, those independent generators can be
captured through `DataStateProvider` with `GeneratorStateBundle`; the bundle
does not capture independent RNG objects copied into workers. Checkpoints also
do not capture AMP scaler state or gradient-accumulation buffers. The restore path
has been exercised against a dropout training step on a single CUDA device; this
does not establish DDP GPU/NCCL or cross-device replay.
Without a data provider, restore still restarts from the configured sampler
epoch's beginning.

Preflight avoids loading tensors into the live model and allocates only new LoRA
parameters when staging topology. Custom constructors/state hooks can still have
side effects or fail during final load; Runtime then latches the restore failure
and prevents continued training until successful recovery. This is not atomic
rollback of arbitrary Python hooks. Optimizer export errors now propagate before
publishing any new checkpoint generation; a prior valid generation is preserved.

CPU tests compare actual next native updates and full experiment resume against
uninterrupted training, including optimizer switches, LoRA/freezing, differential
LR groups, scheduler state, tied parameters, explicit data cursor recovery,
dropout replay, a stochastic Dataset using process-global Python/NumPy/Torch RNG,
and a stochastic map-style Dataset using those RNGs in one spawn worker. A
provider using `GeneratorStateBundle` also restores independent Python, NumPy,
and Torch generators and matches the exact next optimizer update; worker replay
is checked with one and two spawn workers. AMP scaler state and accumulation
buffers are not captured; independent RNG objects copied into workers still
require a broader worker-state contract. This does not establish exact replay
for multi-process training or checkpoints taken mid-epoch or mid-accumulation.

Structural recovery requires an unwrapped, uncompiled model; changed topology or
trainable flags on active distributed/compiled models are rejected. Root LoRA
must be constructed by the caller. FSDP/DeepSpeed retain their existing native
engine path and require matching structural descriptors. ZeRO Stage 2/3 optimizer
shards remain engine-owned and absent from these sidecars; this change does not
establish complete sharded-engine resume. Foreign integrations continue to use
framework-owned native checkpoints.

**Compatibility:** old sidecars without a native contract now require explicit
`allow_legacy=True` through the adapter loading API for migration with known,
matching native objects. Automatic `.resume()` remains strict. Existing versioned
JSON/byte publication and hash verification are unchanged.

## Storage errors and automatic resume

`StorageBackend.load(key)` returns `None` only for confirmed absence; `exists`
and `delete` return `False` only for confirmed absence. Permission, connection,
timeout, credential/SDK initialization and other service failures raise instead
of being interpreted as missing training state. Custom storage implementations
must honor this contract. S3 deletion is idempotent: a successful request may
return `True` even when the key was already absent; WeTrain does not add a
read-before-delete race or promise proof that an object previously existed.

S3 recognizes typed `botocore.exceptions.ClientError` responses with error code
`NoSuchKey`, `NotFound` or `404`. An explicit `NoSuchBucket`, access denial,
throttling, expired credentials and server errors propagate. In particular,
S3 HEAD can return generic 404/403 responses depending on permissions; a 403 is
never converted to absence. See the [S3 HeadObject contract](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/head_object.html).
Response-body read failures propagate and the stream is closed; a cleanup error
does not replace the original read failure.

GCS recognizes `google.api_core.exceptions.NotFound` for object operations;
other failures propagate. Client/bucket initialization is outside object-absence
handling. The SDK remains optional. See the [GCS Blob API](https://docs.cloud.google.com/python/docs/reference/storage/latest/google.cloud.storage.blob.Blob).
Neither backend infers absence from text such as `404` inside an arbitrary
exception message.

`CheckpointManager.load_latest()` returns `None` only for an empty listing.
If the latest listed checkpoint vanishes between listing and reading, it raises
instead of silently selecting an older checkpoint or starting fresh. JSON must
be an object; invalid UTF-8, invalid JSON and JSON `null` are corruption errors.
Automatic resume additionally requires an integer step matching the selected
checkpoint key. Missing, boolean, fractional, string or conflicting step values
are rejected. Older flat integer `step` and current nested `state.step` remain
supported. Explicit `from_step` never falls back to a fresh run.

These rules apply to Experiment, TorchExperiment and Bridge resume. Fix the
storage/credential problem and retry with the same experiment namespace; no
automatic retry, stale-generation fallback or new run is substituted for the
failed read. A caller that deliberately wants a fresh run must explicitly choose
that behavior and an appropriate destination. Correct namespace configuration
and accurate service listings remain caller/backend responsibilities; there is
no distributed lock or transactional list-plus-read guarantee.

Tests use simulated cloud clients and, when the optional SDKs are installed,
real S3 Stubber responses and GCS exception classes. They verify that failed
resume performs no training steps or writes, retry continues from the saved step,
and metadata deletion failure preserves native weights. These are offline
contract checks, not live AWS/GCP IAM or production availability validation.

## Managed sampler epoch and worker prefetch

Managed Torch sets `DistributedSampler.epoch` **before** constructing or resetting
the DataLoader iterator, as required by the [PyTorch sampler contract](https://docs.pytorch.org/docs/main/data.html#torch.utils.data.distributed.DistributedSampler).
Workers can prefetch indices as soon as the iterator is created; changing epoch
after that point leaves the prefetched order one epoch behind. This applies to
both fresh workers and `persistent_workers=True`.

The first iterator is created once, after distributed loader selection. An epoch
already configured on the effective DistributedSampler is preserved; when the
loader is exhausted, Managed increments its active sampler epoch before creating
the next iterator. Explicit BatchSampler wrappers use their `.sampler`, which may
differ from the unused `DataLoader.sampler`; unbatched loaders use the direct
sampler. Arbitrary custom samplers retain their own iteration policy and are not
implicitly assigned an epoch merely because they expose a `set_epoch` method.

Do not change sampler epoch during an active prefetched iteration. Configure it
before adapter construction or before a deliberate weights restore. Weight
restore restarts from the **beginning of the currently configured sampler epoch**
and resets the internal advance counter accordingly. For example:

```python
sampler.set_epoch(7)
exp.torch_adapter.load_weights_bytes(checkpoint_bytes)
# Subsequent data consumption starts with epoch 7, then advances to 8.
```

This is an explicit data-start choice, not recovery of a checkpoint's saved data
cursor. Without a `DataStateProvider`, native sidecars do not persist sampler
cursor/epoch, worker RNG or prefetched batches. An explicit provider can restore
user-owned state in the base single-process, `num_workers=0` contract or under
the restricted epoch-boundary worker option described above. Random
transformations with private state, `IterableDataset` state and exact mid-epoch
replay with workers or distributed ranks still require a broader data-state
contract.
The sampler epoch is also separate from opt-in `Goal.steps_per_epoch` / `state.epoch` reporting.

Regression tests use actual spawn workers (0/1/2), persistent/non-persistent
prefetch, rank 0/1 sampler partitions, nonzero start epochs, custom batching and
native CPU SGD/AdamW training comparisons. A stochastic worker Dataset using
Python, NumPy and Torch RNG also matches the native training trajectory across
epochs; this checks same-run semantics, not worker checkpoint recovery. These
tests do not initialize a multi-rank model process group or establish NCCL/GPU
training correctness. Foreign trainers continue to own their sampler and epoch
lifecycle.


## Isolated policy previews

`experiment.run_sandbox(states)` now isolates policy state as well as graph
state. Previewing a `StageMachineAgent` does not advance the live warmup or
plateau phase, and preview approvals do not consume the live supervisor queue.
Repeated previews start from the current live configuration with fresh local
intervention budgets. Planning also happens only on the preview copies.

Agents containing an opaque client must declare a separate preview client:

```python
class OfflineClient:
    def complete_json(self, messages, *, temperature=0.0):
        return {"action": "none", "reason": "offline preview"}

preview = experiment.run_sandbox(
    states=[{"step": 1, "metrics": {"loss": 1.0}, "learning_rate": 0.1}],
    clone_factories={type(live_client): lambda source: OfflineClient()},
)
```

Here `live_client` is the actual client instance attached to the Agent, and the
factory is registered for its exact type. Returning the same client, or a wrapper
retaining its mutable Python state, is rejected. Resource factories must return a
fresh independent object each time; unrecognized resources fail before policy
hooks. This example is simulated and makes no network call. Do not silently share
sessions, file descriptors or tensor storage with a live training run.

The preview does not execute `apply` or the full Runtime lifecycle. In particular,
it does not forecast the loss after an LR change, replay outcome feedback or
publish current-step shared state. Trusted method code and process globals remain
shared, so this contract does not contain arbitrary I/O or RNG changes. See the
[API contract](API_REFERENCE.md#agentsandbox-and-experimentrun_sandbox).


## Workload soak goal preservation

For `run_workload_bridge_soak`, configure the workload's metric, direction and
threshold on the experiment. For example:

```python
from wetrain import SoakTestConfig, run_workload_bridge_soak

experiment.goal(primary_metric="accuracy", direction="max", target=None, max_steps=100)
report = run_workload_bridge_soak(experiment, train_step, SoakTestConfig(steps=100))
assert report.goal["target"] is None
```

With no target the workload does not stop merely because accuracy is above zero.
Use an explicit target, such as `target=0.9`, to permit that goal-based stop.
`SoakTestConfig.target_loss` applies only to `run_synthetic_bridge_soak`; it never
supplies a default for a workload. Step budget and artifact/retention settings
still come from the soak config. Existing stop signals from Agents are respected.

A valid early goal and completion of the full budget are separate observations.
Inspect `steps_completed`, `status`, `goal` and the individual checks: a constant
metric without a target completes the budget but fails the improvement check.
Final nonfinite values or an unsubstantiated `goal_reached` flag cannot produce a
passing report. See the [API contract](API_REFERENCE.md#workload-soak-goals).


## Trustworthy harness comparisons

The harness CLI carries each runtime's actual status into profile and benchmark
reports. A failure before the first timing sample has unknown mean latency, not
zero. A failure after some training steps remains excluded despite those timings.
Missing, negative, nonnumeric or nonfinite samples are reported and cannot make a
configuration win by artificially reducing its measured mean.

For manually produced reports, supply the actual completed status:

```python
from wetrain.harness import BottleneckAnalyzer, HarnessReporter, StepProfiler

profiler = StepProfiler()
profiler.record(1, {"step_latency_ms": measured_ms})
report = HarnessReporter(profiler, BottleneckAnalyzer(), run_status=runtime_result.state.status).to_dict()
comparison = HarnessReporter.comparison_summary([report])
```

Foreign frameworks can opt into work-normalized comparisons by reporting the
work represented by each native step through the adapter's existing `data`
channel:

```python
result = adapter.report_step(
    {"loss": float(loss)},
    step=step,
    data={
        "work_units": int(tokens_in_batch),
        "work_unit_name": "tokens",
        "work_unit_scope": "rank_local",
    },
)
if result.should_stop:
    native_trainer.should_stop = True
```

The higher-level HF-compatible, Lightning, Keras and YOLO callback builders also
accept `work_unit_extractor`. It receives a `ForeignStepContext` and returns
`WorkUnit(count, name, scope=...)` for the training work represented
by that observation, or `None` when no reliable count is available. Omitting the
scope is supported for single-process runs; distributed runs require it explicitly
to avoid treating equal-sized local batches as a global count. `scope="rank_local"`
declares a count from the current rank; the adapter sums these counts across ranks.
`scope="global"` means each rank already has the same global count, which the
adapter validates without summing. Global counts must be positive;
rank-local counts may be zero on a rank, but their aggregated global count must be
positive. Its `native_event` mapping keeps
the native callback values available: HF uses `args/state/control/logs/kwargs`,
Lightning uses `trainer/pl_module/outputs/batch/batch_idx`, Keras uses
`batch/logs/model`, and YOLO uses `trainer/boundary`.

The callback calls the extractor only for training observations and at most once
per native step. It does not infer counts from configured batch size because
gradient accumulation, packing, filtering, prefetch and distributed sharding can
change the work actually consumed. Compute the count from the corresponding
native input pipeline. In distributed training, declare each rank's local count
with `scope="rank_local"`, or return the same complete global count on every rank
with `scope="global"`.
The adapter aggregates local counts and rejects partial declarations, mismatched
unit names, or inconsistent global values before observing the step. Work-unit
evidence requires `distributed_sync=True`. HF's `TrainingArguments` controls how often `on_log` fires; configure
it to log every step and keep the callback's `log_every=1` when each update must
have its own count and timing sample. The callback option can filter existing
events but cannot increase the Trainer's logging frequency. These declarations
make the work visible to the harness; they do not establish that two runs used
equivalent data or achieved equal quality.

An extractor exception or invalid count stops the callback before checkpoint
publication. Distributed integrations pass this failure through the shared
collective observe phase; every rank must still enter the same native control
boundary.

Declare the count and unit name on every measured step and keep the unit name
stable for the run. The adapter stores the normalized global count and its scope
in state history. Examples may use
`work_unit_name="samples"`; token, frame or episode counts should reflect the
actual work after framework preprocessing. The work-unit name is recorded in
per-step categorical state history, so changing units mid-run is detected and excluded.

Inspect `configs[*].eligible` and `exclusion_reason` before promoting a
configuration. Per-step comparisons require matching training-step budgets,
warmup counts, timing sample counts and step IDs. Work-unit comparisons allow
different step and sample counts, but require one warmup count, the same unit
name and equal total measured work. Set one `--warmup-steps` value to exclude the
same initial native steps from every candidate. No comparable candidates yields
`winner=None` and CLI exit 2; a mixed benchmark can return 0 with a comparable
winner while preserving failures. Work-normalized ranking is observed latency
per declared work unit; the harness cannot verify data order, workload meaning or
training quality. See the
[harness contract](API_REFERENCE.md#harness-benchmark-eligibility).

## Restores and observation provenance

WeTrain binds Agent observations to `TrainingState.timeline_id`. Its checkpoint
restore and rollback paths invalidate prior observations; reporting an explicitly
lower step through Bridge also changes this ID. After an external framework
restores native state at the same or a higher step, the custom integration must
call `bridge.state.advance_timeline()` on its control thread before attempting the
restore, so old observations cannot authorize later writes even if loading fails.
This call invalidates observations; it does not restore weights, optimizer state,
data cursors, or replace the backend's failure/recovery contract.

`max_staleness=None` permits older observations within the current timeline;
it does not permit old-timeline or future-step outcomes. Custom async producers
must keep the captured timeline ID, and custom approval flows must forward the
review's `timeline_id` as `observed_timeline_id` together with `observed_step`.
The REST approval route does this automatically and returns 409 for a stale
request. See the [observation contract](API_REFERENCE.md#observation-timelines-and-stale-decisions).

If native checkpoint loading partially fails, WeTrain keeps the runtime failed
and rejects optimizer, model, scheduler and data mutations until a complete native
restore succeeds. Clearing diagnostic fields does not reopen the gate. Foreign
framework adapters must also honor the recovery flag and complete their own model,
optimizer and data-state recovery before resuming the native loop. See the
[recovery gate contract](API_REFERENCE.md#recovery-required-mutation-gate).

---

## PyTRIO Remote Post-Training Integration

PyTRIO executes heavy forward/backward passes, sampling, and remote checkpointing
on a managed GPU cluster while keeping the step loop and per-step `AdamParams`
construction in local Python. WeTrain attaches via `PyTRIOControlAdapter`
(`wetrain.integrations.pytrio`) without importing `pytrio` unless installed:

```python
import pytrio as trio
from wetrain import Experiment, InterventionPolicy, StageMachineAgent
from wetrain.integrations import build_pytrio_adapter

exp = (
    Experiment("pytrio-grpo-run")
    .model("Qwen/Qwen3.5-4B", lora_rank=8)
    .optimizer("adamw", learning_rate=4e-5)
    .goal(primary_metric="reward", direction="max", target=1.0, max_steps=20)
    .interventions(InterventionPolicy.stage_machine(max_calls=40, min_lr=5e-6, max_lr=1e-4))
    .agent(StageMachineAgent(metric="reward", direction="max", warmup_steps=2, target_lr=4e-5, min_lr=5e-6))
)
adapter = build_pytrio_adapter(exp.bridge(), learning_rate=4e-5, grad_clip_norm=1.0)

# Inside an async GRPO / ReTool / DAPO / GSPO loop:
adam_params = adapter.current_adam_params()  # returns real pytrio.AdamParams
fwd_fut = await training_client.forward_backward_async(datums, loss_fn="importance_sampling")
opt_fut = await training_client.optim_step_async(adam_params)
res = adapter.report_pytrio_step(await fwd_fut, await opt_fut, step=step, extra_metrics={"reward": mean_reward})

# Paired remote checkpoint + WeTrain sidecar (supports double-await & load_state_with_optimizer_async):
await adapter.save_state_and_publish_async(training_client, step=step, required=True)
```

Ready-to-run examples (offline simulated & live `Qwen/Qwen3.5-4B`):
- Simulated smoke: `examples/pytrio_wetrain_demo.py`
- Async GRPO + custom `verifier.py`: `examples/pytrio_grpo/train_grpo_async.py`
- 6-turn code-sandbox ReTool: `examples/pytrio_retool/train_retool_async.py`
- Custom `forward_backward_custom` LN-KL-DPO / SimPO / IPO / CPO: `examples/pytrio_dpo/train_dpo_custom.py`
- Custom `forward_backward_custom` DAPO / GSPO: `examples/pytrio_rl_advanced/train_dapo_gspo.py`
- Live verification report: [WeTrain × PyTRIO RL Evidence](experiments/WeTrain_PyTRIO_RL_POSTTRAINING_2026-12-04.md)

