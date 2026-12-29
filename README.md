# WeTrain

[![PyPI](https://img.shields.io/pypi/v/wetrain.svg?cacheSeconds=300)](https://pypi.org/project/wetrain/) [![Python](https://img.shields.io/pypi/pyversions/wetrain.svg)](https://pypi.org/project/wetrain/) [![CI](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml)

[English](README.md) · [中文](README.zh-CN.md) · [Report](arxiv_repro/paper/main.pdf) · [Integrate](docs/integration-guide.md) · [**Interactive demos ↗**](https://islinxu.github.io/WeTrain/#demos) · [Architecture](#architecture)

**Catch bad updates before they reach the optimizer.** WeTrain helps workers skip the same update, limits what agents can change and records decisions for replay. Your framework keeps the loop, optimizer and checkpoints.

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/impact.mobile.svg">
  <img src="docs/assets/impact.svg" width="100%" alt="A bad label at step 8 sends the unguarded weight off course. A veto reduces final validation MSE from 2.957743 to 0.005607.">
</picture>

The plot shows a synthetic regression task. The three comparisons below it come from separate CPU demos of simulated workers, checkpoint recovery and agent permissions. Arrows run from baseline to WeTrain.

## Quick start

Python 3.10+ · CPU · [v0.1.1](https://github.com/isLinXu/WeTrain/releases/tag/v0.1.1)

This patch fixes asynchronous shadow branch timeouts on Python 3.10 and improves TRL callback type checking. Upgrade with `python -m pip install --upgrade wetrain`.

Install from [PyPI](https://pypi.org/project/wetrain/). The six offline demos run without a GPU or model downloads.

### safety

```bash
python -m pip install wetrain
python -m wetrain demo safety
```

Skip a bad label at step 8. Synthetic validation MSE falls from **2.957743 to 0.005607**.

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/safety.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/training-safety.svg">
  <img src="docs/assets/terminal/safety.gif" alt="python -m wetrain demo safety — Only the pre-update veto keeps the model weight moving toward 2 after the bad label at step 8" width="100%">
</picture>

Restoring weights alone leaves AdamW’s momentum corrupted. WeTrain blocks the update before either changes.

[Watch GIF](docs/assets/terminal/safety.gif) · [Terminal log](docs/assets/terminal/safety.cast)

<details>
<summary>safety · static comparison</summary>

![Only the pre-update veto keeps the model weight moving toward 2 after the bad label at step 8](docs/assets/training-safety.svg)

</details>

<details>
<summary>Inspect optimizer moments, errors and threshold controls</summary>

All runs fit `y = 2x` from zero. The gradient norm reaches 101.38 at step 8. Both safeguards use a limit of 6.

| Strategy | AdamW updates | First moment at step 8 | Final weight (target 2) | Validation MSE ↓ |
|---|---:|---:|---:|---:|
| No protection | 24 | −1.733 → 8.578 | 0.4618 | 2.957743 |
| Restore weights after the update | 24 | −1.733 → 8.578 | 0.5000 | 2.812438 |
| **WeTrain pre-update veto** | **23** | **−1.733 → −1.733** | **1.9330** | **0.005607** |

**Look at the first moment.** It changes sign even when the weights are restored. When WeTrain’s `PreCommitGate` vetoes the update, the loop skips the entire step, preserving the weight, both moments and the step counter. Try changing the threshold to see when this helps.

| Append to `python -m wetrain demo safety` | What to look for |
|---|---|
| `--clean` | Remove the fault. All three runs reach 0.000423 MSE with zero vetoes. |
| `--max-grad-norm 200` | A high threshold lets the fault through. All runs match. |
| `--clean --max-grad-norm 1` | A low threshold blocks healthy updates. |
| `--json` | Get the weight trajectory, final error, step 8 moments and intervention reasons. |

The [demo](src/wetrain/cli/safety_demo.py) computes this scalar regression live. It illustrates optimizer state, without estimating GPU savings or accuracy gains on larger models. A local threshold check can also stop this particular fault.

</details>

## Six CPU demos with measured results

[Protect updates](#safety) · [Keep replicas aligned](#distributed) · [Recover](#recovery) · [Adapt LR](#adaptive-lr) · [Review proposals](#agent) · [Replay decisions](#replay)

The demos need no extra packages. From a source checkout, enter `src` to run them without installing. Replace `safety` with a heading below. Try `--clean` for healthy inputs or `--json` for raw results. After installation, use `wetrain demo <name>` anywhere.

These offline simulations use controlled inputs. The GIFs replay local runs at reading speed. On small screens, use **Watch GIF** to open the full recording.

### distributed

**What if only one worker sees NaN?** Two ranks run in memory. Only R1 reports a fault at step 3. Independent checks let R0 take an extra step, leaving a weight gap of 0.099501. A shared veto keeps the **final gap at zero**. See the [reproduction guide](arxiv_repro/README.md) for real two-process Gloo.

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/distributed.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/distributed.svg">
  <img src="docs/assets/terminal/distributed.gif" alt="python -m wetrain demo distributed — At step 3 independent ranks disagree, while both shared ranks skip." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/distributed.gif) · [Terminal log](docs/assets/terminal/distributed.cast)

<details>
<summary>distributed · static comparison</summary>

![At step 3 independent ranks disagree, while both shared ranks skip.](docs/assets/distributed.svg)

</details>

### recovery

**Can you trust a checkpoint just because it loads?** The step 16 file still parses after its weight is altered. Verification falls back to step 8. A further 16 updates match the full restart’s weight, moments and counter with **8 fewer updates**.

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/recovery.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/recovery.svg">
  <img src="docs/assets/terminal/recovery.gif" alt="python -m wetrain demo recovery — Verified recovery matches the restart weight of 1.981599. Trusting the damaged file gives -4.157878." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/recovery.gif) · [Terminal log](docs/assets/terminal/recovery.cast)

<details>
<summary>recovery · static comparison</summary>

![Verified recovery matches the restart weight of 1.981599. Trusting the damaged file gives -4.157878.](docs/assets/recovery.svg)

</details>

### adaptive-lr

**Can a run recover from a learning rate that is too high?** On the same quadratic objective, ten SGD steps at 1.1 drive loss to 153.35. Through the bridge, `AdaptiveLRAgent` halves the rate at step 4 and reaches **1.19e-13**. A tuned fixed rate of 0.4 does slightly better.

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/adaptive-lr.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/adaptive-lr.svg">
  <img src="docs/assets/terminal/adaptive-lr.gif" alt="python -m wetrain demo adaptive-lr — Log loss diverges at 1.1 and converges with both the adaptive rate and a tuned constant." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/adaptive-lr.gif) · [Terminal log](docs/assets/terminal/adaptive-lr.cast)

<details>
<summary>adaptive-lr · static comparison</summary>

![Log loss diverges at 1.1 and converges with both the adaptive rate and a tuned constant.](docs/assets/adaptive-lr.svg)

</details>

### agent

**What rate should the host keep after a rejected proposal?** A script calls the MCP review tool in process. Two of four proposals exceed the allowed range. Keeping the last approved rates of 4e-5 and 2e-5 cuts **out-of-range changes from 2 to 0**. No LLM or live optimizer is involved.

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/agent.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/agent.svg">
  <img src="docs/assets/terminal/agent.gif" alt="python -m wetrain demo agent — The shaded band marks the allowed rates. Proposals 2 and 4 are rejected." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/agent.gif) · [Terminal log](docs/assets/terminal/agent.cast)

<details>
<summary>agent · static comparison</summary>

![The shaded band marks the allowed rates. Proposals 2 and 4 are rejected.](docs/assets/agent.svg)

</details>

### replay

**Which step would a stricter KL limit catch first?** On one synthetic six-step log, lowering the limit from 1.0 to 0.1 moves the first veto **from step 5 to step 3**. Add `--max-kl 1` to recover the original decisions. Replay cannot predict retrained accuracy or GPU savings.

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/replay.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/replay.svg">
  <img src="docs/assets/terminal/replay.gif" alt="python -m wetrain demo replay — Replay skips steps 3 through 5. The original policy skips only step 5." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/replay.gif) · [Terminal log](docs/assets/terminal/replay.cast)

<details>
<summary>replay · static comparison</summary>

![Replay skips steps 3 through 5. The original policy skips only step 5.](docs/assets/replay.svg)

</details>

<details>
<summary>Rebuild charts and record GIFs</summary>

[Inspect the five comparisons](src/wetrain/cli/control_demos.py) · [Chart generator](scripts/render_demo_charts.py)

Back at the repository root, run `python scripts/render_demo_charts.py` to recompute and redraw every chart. Add `--check` to verify the files without overwriting them.

Run from the repository root on macOS or Linux. The recorder executes all six commands through a pseudo-terminal and saves timed asciicast v2 files. Only GIF rendering needs Pillow. These commands replace the local recordings.

```bash
python -m pip install Pillow
python scripts/record_demo_gifs.py
```

Use `--mode render` to render existing recordings only. Pass `--font /path/to/mono.ttf` to choose a monospaced font.

</details>

## Architecture

[![Figure 1. Adapters connect host frameworks to the WeTrain control kernel](docs/assets/architecture.png)](docs/assets/architecture.png)

The report tests 12 of the 19 adapter targets with proxy workloads. A pre-update veto requires a host hook that honors the decision. [Open the original vector figure ↗](arxiv_repro/paper/figures/fig1/1/picture.pdf)

<details>
<summary>Component overview</summary>

```text
Experiment / TorchExperiment / GenericTrainingBridge
    -> Runtime state, graph, memory, checkpoints, artifacts
        -> AgentOrchestrator
            -> RuntimeBlackboard + coordination strategy
                -> MutationHandler / RuntimeMutationProvider
                    -> backend mutation, governed state transition
```

Agents never receive the full `Runtime`. They propose decisions from isolated state snapshots and apply changes strictly through the governed `MutationProvider` contract. Core APIs (`Experiment`, `Goal`, `GenericTrainingBridge`) import without PyTorch; torch-backed symbols load lazily on first access.

</details>

## Protect your own training loop

WeTrain is an agent-native training control plane. With the [Bridge](docs/integration-guide.md), your framework keeps its training loop, optimizer and checkpoints.

Measure gradient norms on healthy batches before choosing a limit. This single-process PyTorch example assumes one update per batch. The limit of 6 is specific to the demo. Run this after installing WeTrain and PyTorch.

<details>
<summary>Run the PyTorch example</summary>

```python
import torch
from wetrain.governance import PreCommitGate, PreCommitGatePolicy

# Replace this setup with your model, optimizer, loss and batches.
model = torch.nn.Linear(1, 1, bias=False)
torch.nn.init.zeros_(model.weight)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
loss_fn = torch.nn.MSELoss()
loader = [
    (torch.tensor([[1.0]]), torch.tensor([[-50.0 if i == 8 else 2.0]]))
    for i in range(1, 25)
]

gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=6.0))
for step, (x, y) in enumerate(loader, start=1):
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    norm = torch.nn.utils.get_total_norm(grads)
    metrics = {"grad_norm": norm.item(), "loss": loss.item()}
    decision = gate.evaluate(step=step, metrics=metrics)
    if not decision.commit:
        print("Skipped", step, decision.triggers)
        continue
    optimizer.step()
print(f"Final weight: {model.weight.item():.4f}")  # 1.9330
```

Use a PyTorch version with `get_total_norm`. With AMP, unscale gradients before checking. With gradient accumulation, check only at the update boundary. Advance update-based schedulers only on committed steps. A callback that runs after the optimizer cannot veto that update.

</details>

## Where WeTrain helps

- **Workers skip different steps and replicas drift.** Have every rank call `DistributedPreCommitBarrier.evaluate_synchronized` in the same order and honor the shared decision. Disagreements fell from 3/3 to 0/3 injected faults in one two-GPU DDP comparison.
- **Each framework needs its own monitoring logic.** Expose observations through a [bridge](docs/integration-guide.md) and reuse policies. Enable writes only where the adapter supports them.
- **An agent can change the learning rate without limits.** Bind the optimizer, set bounds, call limits and cooldowns with `InterventionPolicy`, and review proposals through MCP.
- **A stricter threshold might reject healthy steps.** Run `wetrain-control replay` on an existing flight log to compare decisions. Replay cannot predict the final quality of a retrained model.

<details>
<summary>Distributed updates, MCP configuration and offline replay</summary>

```python
from wetrain.governance import DistributedPreCommitBarrier, TorchDistributedBackend

# After process group initialization, wrap the gate above on every rank.
barrier = DistributedPreCommitBarrier(gate, backend=TorchDistributedBackend())
# Inside the loop, replace the local gate.evaluate call with this collective.
decision = barrier.evaluate_synchronized(
    step=step, local_metrics={"grad_norm": norm.item(), "loss": loss.item()}
)
```

Point your MCP client at a Python environment with WeTrain installed.

```json
{
  "mcpServers": {
    "wetrain": {
      "command": "python",
      "args": ["-m", "wetrain.governance.control_cli", "mcp-serve"]
    }
  }
}
```

```bash
wetrain-control replay run.wtflight.jsonl --max-kl 0.10 --html-out report.html
wetrain-control ui --flight-log run.wtflight.jsonl
wetrain-control doctor --format markdown
```

</details>

## Current Status

| Item | Status |
| --- | --- |
| Version | v0.1.1 |
| Runtime | Python >= 3.10 |
| License | MIT |
| Tests | [Reproduction checks](arxiv_repro/README.md) |
| Best fit today | Local experiments, PyTorch/MLX runs, RLVR/post-training supervision, foreign-trainer integration |
| Not production-ready yet | Multi-node NCCL validation, DeepSpeed Stage 2/3 in production |

- Acceptance checklist: [docs/plans/agent-driven-training-acceptance.md](docs/plans/agent-driven-training-acceptance.md) (ZH)
- CI coverage & boundaries: [docs/integration-support-matrix.md](docs/integration-support-matrix.md)
- Public API & shim policy: [docs/public-api-surface.md](docs/public-api-surface.md)

## Reproduce the technical report

The report is under review at arXiv. Use the repository checkout for scripts and archived data.

[Report PDF](arxiv_repro/paper/main.pdf) · [Reproduction guide](arxiv_repro/README.md) · [Numeric records](arxiv_repro/archive/) · [Two-GPU study](docs/experiments/WeTrain_TRL_NCCL_AND_AGENT_OUTER_LOOP_2026-12-26.md)

Run from the repository root with Python 3.12 recommended. After installation, the analysis works offline in one checkout without GPUs, weights or service credentials.

<details>
<summary>Verify archived results</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[repro]"
python arxiv_repro/reproduce.py verify
```

</details>

`verify` checks file digests and recomputes results from 44 evaluation files, 72 SFT runs and 16 completed TRL runs. One failed NaN attempt has no score. Outputs go to `artifacts/report/verify/`.

- **DDP fault injection** — Maximum final parameter gap fell from 4.61e−5 to zero. One paired comparison on two A800s. Clean FSDP2 mean accuracy fell 2.60 pp.
- **High initial LR in SFT** — Strict 2.67%, gradual recovery 10.83%, plateau rule 13.83%. Gradual recovery temporarily relaxed the ceiling. Permissions differed.
- **4B curriculum** — +5.99 pp over GRPO on average. 64 reused items. Two of three seeds improved. Seed-level p = 0.50.

To run new local experiments, install a Gloo-enabled PyTorch build and allow loopback sockets.

<details>
<summary>Run fresh CPU experiments</summary>

```bash
python -m pip install torch
python arxiv_repro/reproduce.py cpu
```

</details>

The local run covers 19 adapter contracts, 100 MCP cases, ICVL autograd, 1,008 two-process decisions and AdamW fault injection. Contract checks include simulated clients. Twelve targets use proxy workloads. The host must honor vetoes and restores. Two-GPU and PyTRIO launchers require separate setup and default to preview mode.

Offline verification and the CPU experiments require no API keys. The optional Tencent LKEAP examples read `WETRAIN_LKEAP_API_KEY` from the environment. Keep credentials out of source files.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install wetrain
```

For development, run `python -m pip install -e .` at the repository root. Without an editable install, pass `PYTHONPATH=src` when running scripts or examples.

<details>
<summary>Optional packages and validation</summary>

```bash
pip install -e ".[dev]"                  # development & CI tools
pip install -e ".[huggingface]"          # optional Transformers/Accelerate extra
pip install -e ".[server]"               # optional REST/WebSocket server (included in .[dev])
```

Common validation gates:

```bash
python scripts/validate_dev.py            # fast gate: unit tests + lint + mypy + docs
python scripts/validate_dev.py --foreign  # include foreign trainer endpoint checks
python scripts/validate_dev.py --full     # full pytest + foreign checks
python scripts/sync_docs.py --check       # verify README version, test count, and subset table
```

</details>

See [docs/server-deployment.md](docs/server-deployment.md) for REST server authentication (`WETRAIN_API_KEY`) and deployment notes. TRL, LLaMA-Factory, Unsloth, MS-Swift, and other external trainers require their own framework dependencies.

## Integration Modes

### 1. External Framework Bridge (Recommended)

Keep ownership of the training loop in your framework and call `observe_step` each iteration:

<details>
<summary>Show the Bridge example</summary>

```python
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy

bridge = (
    Experiment("external-loop")
    .model("external_model", weight=0.0)
    .optimizer("sgd", learning_rate=0.08)
    .goal(primary_metric="loss", direction="min", target=0.01, max_steps=100)
    .interventions(
        InterventionPolicy.learning_rate(
            max_calls=8,
            cooldown_steps=3,
            min_lr=1e-5,
            max_lr=0.2,
        )
    )
    .agent(AdaptiveLRAgent())
    .bridge()
)

for step in range(1, bridge.goal.max_steps + 1):
    lr = bridge.graph.get("optimizer").config["learning_rate"]
    loss = framework_train_step(learning_rate=lr)
    result = bridge.observe_step(
        step=step,
        metrics={"loss": loss},
        optimization={"learning_rate": lr},
    )
    if result.should_stop:
        break

final = bridge.finish()
```

</details>

<details>
<summary>Managed loops and RL adapters</summary>

### 2. Python-First Runtime

```python
from wetrain import AdaptiveLRAgent, Experiment

result = (
    Experiment("linear-regression")
    .model("linear_model", weight=0.0, bias=0.0)
    .optimizer("sgd", learning_rate=0.08)
    .goal(primary_metric="loss", direction="min", target=0.002, max_steps=80)
    .agent(AdaptiveLRAgent())
    .runtime(training_step)
    .run()
)
```

### 3. Managed PyTorch

```python
from wetrain import AdaptiveLRAgent, TorchExperiment

result = (
    TorchExperiment("torch-run")
    .torch(model=model, optimizer=optimizer, dataloader=dataloader, loss_fn=loss_fn)
    .goal(primary_metric="loss", direction="min", target=0.02, max_steps=60)
    .agent(AdaptiveLRAgent())
    .run()
)
```

### Drop-In RL / Post-Training Adapters

```python
from wetrain import Experiment, InterventionPolicy, KLDivergenceGuard
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import (
    build_pytrio_adapter, build_verl_adapter, build_trl_callback,
)

exp = (
    Experiment("rl-run")
    .interventions(InterventionPolicy.learning_rate(min_lr=1e-6, max_lr=2e-4))
    .agent(KLDivergenceGuard(max_kl=0.10, metric="kl"))
)

# PyTRIO (remote RL API with PreCommitGate)
adapter = build_pytrio_adapter(
    exp.bridge(), learning_rate=5e-5,
    pre_commit_gate=PreCommitGate(PreCommitGatePolicy(max_kl=0.10)),
)
# verl: build_verl_adapter(exp.bridge(), optimizer=actor_optimizer)
# trl:  callbacks=[build_trl_callback(exp.bridge())]
```

Full adapter recipes (`pytrio`, `twinkle`, `verl`, `trl`, `openrlhf`, `torchtune`, `megatron`, `torchtitan`, `deepspeed`, `mlx_lm`, `diffusers`, `lerobot`, `areal`, `axolotl`, `accelerate`, `ray_train`, `slime`, `tunix`, `optax`, `keras`, `lightning`, `yolo`, `llamafactory`, `unsloth`, `ms_swift`) live in [docs/integration-guide.md](docs/integration-guide.md).

</details>

## Safety Governance & Readiness

Every built-in training write requires an explicit rule in `InterventionPolicy`; an empty policy authorizes no mutations. Agent-initiated checkpoint restores require `.with_restore_checkpoint(...)`. Automatic rollback defaults to `magnitude_guard_factor=10.0` so post-window blow-ups remain guarded (pass `None` for legacy clear-on-pass or `persist_watch=True` for full-run monitoring).

<details>
<summary>CI readiness checks</summary>

Sandbox previews (`experiment.run_sandbox(...)`) clone agent, supervisor, graph, and input state without invoking `apply`. For pre-flight and CI checks:

```bash
wetrain readiness artifact --root artifacts --run generic-bridge-demo --json
wetrain readiness soak --root artifacts --name wetrain-soak --steps 1000 --json
wetrain readiness batch --root artifacts --name wetrain-validation --json
wetrain readiness workload --factory soak_factory.py:build --steps 1000 --json
```

Readiness exit code `0` means no errors; `2` indicates production-blocking issues.

</details>

## Control-Plane CLI & Common Commands

<details>
<summary>Show CLI commands</summary>

```bash
# Control-plane certification, What-If replay, doctor, MCP server, and live UI
wetrain-control doctor --format markdown
python -m wetrain.governance.control_cli certify --adapter all
python -m wetrain.governance.control_cli replay run.wtflight.jsonl \
    --max-kl 0.10 --html-out report.html
python -m wetrain.governance.control_cli mcp-serve
python -m wetrain.governance.control_cli ui --flight-log run.wtflight.jsonl

# Core CLI (artifacts, dashboard, memory, spec, research)
wetrain artifacts list --root artifacts
wetrain dashboard compare --root artifacts --json
wetrain memory search loss \
    --store artifacts/linear-regression-mvp/memory-store.sqlite --json
wetrain research run --factory examples/auto_research_demo.py:build \
    --root artifacts --name auto-research-demo --json
wetrain spec run artifacts/some-experiment/execution_spec.json --json
```

For `LLMAdvisorAgent` (Ollama native `/api/chat` and OpenAI-compatible endpoints), `AutoResearchLoop`, `confirm_candidate`, `FrozenLRAgent`, `StageMachineAgent`, `SharedAgentBus`, lifecycle callbacks, and `TorchAutoTrainConfig`, see [docs/API_REFERENCE.md](docs/API_REFERENCE.md) and [docs/TUTORIAL.md](docs/TUTORIAL.md).

</details>

## Quick Demos

<details>
<summary>More examples by framework</summary>

```bash
PYTHONPATH=src python3 examples/linear_regression_mvp.py
PYTHONPATH=src python3 examples/torch_linear_regression.py
PYTHONPATH=src python3 examples/generic_bridge_demo.py
PYTHONPATH=src python3 examples/foreign_adapter_demo.py
PYTHONPATH=src python3 examples/rl_control_plane_frameworks_demo.py
PYTHONPATH=src python3 examples/mlx_lm_wetrain_demo.py
```

See `examples/` (including `pytrio_grpo/`, `pytrio_dpo/`, `pytrio_retool/`, `pytrio_rl_advanced/`, `optax_wetrain_demo.py`, `keras_wetrain_demo.py`, `hf_trainer_wetrain_demo.py`, `yolo_wetrain_demo.py`) and `scripts/verify_rl_and_distributed_adapters.py` for the full runnable catalog.

</details>

## Supported PyTorch Subset

<details>
<summary>List supported operations</summary>

Built-in execution-spec export/rebuild covers the narrow subset below; custom modules, losses, optimizers, schedulers, and map-style datasets can be extended via `Torch*CodecRegistry`. For external trainers, prefer the Bridge path.

| Category | Supported |
| --- | --- |
| Modules | `Linear`, `ReLU`, `Tanh`, `Sigmoid`, `LeakyReLU`, `GELU`, `ELU`, `SiLU`, `Hardtanh`, `Identity`, `Dropout`, `Embedding`, `Flatten`, `LayerNorm`, `Conv1d`, `Conv2d`, `Conv3d`, `BatchNorm1d`, `BatchNorm2d`, `MaxPool1d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Sequential` |
| Optimizers | `SGD`, `Adam`, `AdamW` |
| Schedulers | `StepLR`, `CosineAnnealingLR`, `ReduceLROnPlateau` |
| Loss functions | `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `BCEWithLogitsLoss`, `BCELoss`, `CrossEntropyLoss`, `NLLLoss`, `KLDivLoss` |
| Dataset export | `TensorDataset` |
| Runtime LoRA | `nn.Linear` modules |

</details>

## Current Limitations

- **Distributed**: CPU/Gloo multi-process DDP (`run_distributed` / `env://`) is covered; multi-GPU NCCL smoke runs automatically when >= 2 GPUs are available. Multi-node NCCL and DeepSpeed Stage 2/3 are not yet production-validated.
- **Checkpointing & ZeRO**: FSDP / DeepSpeed ZeRO wrapping and full `state_dict` gather for weight sidecars are wired; ZeRO stage >= 2 optimizer state is intentionally omitted from sidecars.
- **LoRA**: Runtime LoRA currently targets `nn.Linear` modules.
- **Agents & Critics**: Many built-in agents are simple threshold or plateau policies (use `StageMachineAgent` for multi-phase LR). Online RLVR critic gating defaults to safe clamp (`alpha=0`) until calibrated value separation is verified.
- **LLM Advisors**: Local advisors can add step latency; prefer compact JSON, small token budgets, or asynchronous/infrequent calls.
- **Readiness**: Readiness checks are operational guardrails, not a formal safety proof.

## Documentation & Agent Entrypoints

[Release notes](RELEASE_NOTES.md)

| Resource | Purpose |
| --- | --- |
| [API](docs/API_REFERENCE.md) | Complete API reference & contracts |
| [Integration](docs/integration-guide.md) | External framework integration guide |
| [Support](docs/integration-support-matrix.md) | CI coverage, conditional checks, and boundaries |
| [API tiers](docs/public-api-surface.md) | Stable API tiers and flat-shim convergence policy |
| [Tutorial](docs/TUTORIAL.md) | Step-by-step tutorial |
| [Server](docs/server-deployment.md) | REST/WebSocket server deployment |
| [RLVR](docs/experiments/WeTrain_Control_Plane_Benchmark_Report.md) | Live RLVR benchmark report & SwanLab links |
| [TRL / MCP](docs/experiments/WeTrain_TRL_NCCL_AND_AGENT_OUTER_LOOP_2026-12-26.md) | 2×A800 TRL NCCL, barrier scaling & 72-run LLM outer-loop MCP study |
| [AGENTS.md](AGENTS.md) / [CLAUDE.md](CLAUDE.md) / [Skill](.cursor/skills/wetrain/SKILL.md) | Repository conventions for coding agents |

## Project Layout

<details>
<summary>Browse directories</summary>

```text
src/wetrain/          Core library (domain packages + frozen compatibility shims)
examples/             Runnable demos (managed, bridge, RLVR, foreign frameworks)
tests/                Unit, property, and integration tests
docs/                 Guides, API reference, experiment reports, archive
scripts/              Dev gates, doc sync, and verification scripts
artifacts/            Local run outputs (gitignored)
```

</details>

## Roadmap

1. Multi-node NCCL and production DeepSpeed Stage 2/3 validation.
2. ~~Stateful multi-stage agents~~ (`StageMachineAgent` / `PolicyPhase`).
3. ~~Inter-agent read-only sharing~~ (`SharedAgentBus` / `AgentSnapshot`).
4. ~~Storage backends (`S3`/`GCS` via `wetrain[storage]`)~~.
5. Pluggable per-sample loss strategies and calibrated critic value heads.
6. Enhanced live HTTP/SSE control-plane dashboard.
