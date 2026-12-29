# WeTrain · Training Harness & Runtime

[![PyPI](https://img.shields.io/pypi/v/wetrain?color=0073b7&label=PyPI&cacheSeconds=300)](https://pypi.org/project/wetrain/) [![Python](https://img.shields.io/pypi/pyversions/wetrain.svg)](https://pypi.org/project/wetrain/) [![CI](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml)
[![arXiv 2612.45090](https://img.shields.io/badge/arXiv-2612.45090-B31B1B.svg)](https://arxiv.org/abs/2612.45090) [![Hugging Face Papers](https://img.shields.io/badge/Hugging%20Face-Papers-FFD21E.svg)](https://huggingface.co/papers/2612.45090)

[中文](README.zh-CN.md) · [Interactive demos](https://islinxu.github.io/WeTrain/#demos) · [PyTorch](#pytorch) · [Replay](#test-a-policy-on-past-runs) · [Frameworks](#frameworks) · [Six demos](#six-cpu-demos) · [Paper](#paper-and-experiment-data)

**Keep a bad batch out of AdamW’s memory.** A single NaN can corrupt the weights and the moving averages used by every subsequent update. WeTrain checks the gradients your optimizer is about to use. Keep your training loop, scheduler and checkpoints.

### Protect an update in two lines

Install [WeTrain v0.1.4 from PyPI](https://pypi.org/project/wetrain/0.1.4/) with `python -m pip install wetrain==0.1.4` in your existing training environment. Add two lines after creating your optimizer. Prefer to observe first? Use the [read-only monitor](#observe-without-changing-training).

```python
import wetrain
guard = wetrain.protect(optimizer, max_grad_norm=10.0, lr_factor=0.5)
```

For **Hugging Face Trainer, TRL or Lightning**, pass `trainer` instead of `optimizer` before `train()` or `fit()`. Run your usual loop. Inspect `guard.summary()` and call `guard.detach()` when done. [Compare all four frameworks](#compare-protected-training).

| Five attempts on CPU | AdamW updates retained | Final weights and moments |
| --- | ---: | --- |
| Clean training | 5 | Finite |
| NaN at step 2 | 5 | Non-finite |
| Same NaN with protection | 4 | Finite |

In all four examples the guard clears the bad gradients before AdamW can write. With the settings above, the next three updates use **50% → 75% → 100%** of each group’s scheduled learning rate. The threshold is illustrative. `wetrain.protect(optimizer)` alone checks for NaN and infinity and leaves the learning rate unchanged.

### Observe without changing training

The same package includes a read-only monitor. Call `attach` after creating your PyTorch optimizer.

```python
import wetrain
monitor = wetrain.attach(optimizer)
```

Using **Hugging Face Trainer, TRL or Lightning**? Pass `trainer` in place of `optimizer`. Train as usual, inspect `monitor.summary()`, then call `monitor.detach()`. Observation leaves your learning rate, stopping rules and checkpoints alone. [Run a real CPU example for your framework](#frameworks).

### See a failure first

No training job handy? Compare a bad batch with a clean one. All six CPU demos run on Python 3.10+ without a training framework or model downloads.

```bash
python -m pip install --upgrade wetrain
python -m wetrain demo safety
python -m wetrain demo safety --clean
```

**Watch step 8.** A bad label reverses AdamW’s first moment. Restoring the weight leaves that error in the optimizer. Skipping the update preserves both. With clean data, all three runs finish at the same validation MSE (0.000423).

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/impact.mobile.svg">
  <img src="docs/assets/impact.svg" width="100%" alt="A bad label at step 8 sends the unguarded weight off course. A veto reduces final validation MSE from 2.957743 to 0.005607.">
</picture>

The curve is a synthetic regression. The three comparisons below it are separate CPU demos. [Inspect the numbers and recording](#safety).

**When does WeTrain help?** A local `if` catches this spike. The harder parts are keeping workers in sync and finding out what else your rule would reject.

- **Building a trainer?** Use the [runtime](#pytorch) to give each worker the same veto rule, then [synchronize the decision](#frameworks) so one bad rank cannot leave its peers an update ahead.
- **Studying a policy?** Use the [harness](#test-a-policy-on-past-runs) to compare which steps two rules reject on the same trace. Spend the next training run measuring the effect on quality.

## Compare protected training

Get the example scripts for the matching PyPI release. If you already have the v0.1.4 checkout, start in its root directory.

```bash
git clone --depth 1 --branch v0.1.4 https://github.com/isLinXu/WeTrain.git
cd WeTrain
```

Choose one row and run both commands. Each example runs two fault experiments, each with a clean baseline, an unguarded fault and a guarded fault. All use real backward passes and locally generated models and data.

| Framework | Install from PyPI | Compare on CPU |
| --- | --- | --- |
| [PyTorch · AdamW](examples/protect_pytorch.py) | `python -m pip install "wetrain[pytorch]==0.1.4"` | `python examples/protect_pytorch.py` |
| [HF Trainer · BERT](examples/protect_hf.py) | `python -m pip install "wetrain[huggingface]==0.1.4"` | `python examples/protect_hf.py` |
| [TRL · SFTTrainer, Python 3.11+](examples/protect_trl.py) | `python -m pip install "wetrain[trl]==0.1.4"` | `python examples/protect_trl.py` |
| [Lightning · accumulation](examples/protect_lightning.py) | `python -m pip install "wetrain[lightning]==0.1.4"` | `python examples/protect_lightning.py` |

**What if the gradient looks fine?** Each example also injects infinity into AdamW’s first moment *after* an update. With `rollback=True` the guard restores the pre-step parameters and optimizer state. This costs a snapshot per attempted write. It does not rewind the data loader, buffers, scheduler or RNG.

Use one process, full precision and a native SGD, Adam or AdamW optimizer. Lightning needs one automatic optimizer. The check sees gradients **after** any trainer clipping. Trainer step counts and schedules can advance even on a veto. For a custom loop, use `guard.last_committed` to advance an update-based scheduler. These fault injections test state integrity. Measuring accuracy requires separate evaluation. [Integration details and limits](docs/integration-guide.md#protect-native-training)

## PyTorch

Run this single-process example with PyTorch installed. It uses a real AdamW optimizer. The gate only returns a decision. Your loop enforces it with `if decision.commit`.

```python
import torch
from wetrain.governance import PreCommitGate, PreCommitGatePolicy

weight = torch.nn.Parameter(torch.zeros(()))
optimizer = torch.optim.AdamW([weight], lr=0.1)
gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=6.0))

for step in range(1, 25):
    optimizer.zero_grad()
    target = -50.0 if step == 8 else 2.0
    loss = (weight - target).square()
    loss.backward()

    metrics = {"loss": loss.item(), "grad_norm": weight.grad.norm().item()}
    decision = gate.evaluate(step=step, metrics=metrics)
    if decision.commit:
        optimizer.step()
    else:
        print("Skipped", step, decision.triggers)

print(round(weight.item(), 4))
```

Expect one skip at step **8** and a final weight of **1.933** (target 2). Change `6.0` to `200.0` and the spike gets through. The final weight drops to **0.4618**.

**In your loop**, start by logging decisions on healthy batches. Pick a limit from your own gradient norms. Pass the global norm of all gradients being updated, after AMP unscaling and before clipping. Check only at the end of accumulation. Clear rejected gradients and advance update-based schedulers only after an update.

## Test a policy on past runs

**Which updates would change if you tightened the KL limit?** The same six logged values give different decisions at steps 3 and 4. Both rules reject step 5.

```bash
python -m wetrain demo replay
python -m wetrain demo replay --max-kl 1
```

Replace the list with your own KL values. This works with the PyPI package and needs no GPU.

```python
from wetrain.governance import PreCommitGate, PreCommitGatePolicy

trace = [0.01, 0.04, 0.25, 0.60, 1.40, 0.05]
for limit in (1.0, 0.1):
    gate = PreCommitGate(PreCommitGatePolicy.for_rlvr(max_kl=limit))
    skipped = []
    for step, kl in enumerate(trace, 1):
        if not gate.evaluate(step=step, metrics={"kl": kl}).commit:
            skipped.append(step)
    print(limit, skipped)  # 1.0 [5] then 0.1 [3, 4, 5]
```

Replay holds the observations fixed. To measure a change in accuracy, rerun training with the same budget and held-out evaluation.

**Have a training log?** Starting with v0.1.2, the PyPI package can compare decisions directly from a CSV. [Download the six-step example](https://islinxu.github.io/WeTrain/replay_updates.csv) and run these commands in the download directory.

```bash
wetrain-control replay replay_updates.csv --max-grad-norm 6 --html-out report.html
wetrain-control replay replay_updates.csv --max-grad-norm 10 --format json
```

Open `report.html`. At step 3, the gradient norm was 8.3. The original policy allowed that update and the limit of 6 would skip it. Both reject step 5. Raising the limit to 10 reproduces all six original decisions.

Use your own `step,grad_norm,committed` columns. Without `committed`, the baseline assumes all logged updates ran. [CSV and flight log options](docs/integration-guide.md#offline-replay).

## Frameworks

Before `trainer.train()` or Lightning’s `trainer.fit(...)`, add these lines. Hugging Face and TRL keep their logging schedule. Set `logging_steps=1` when building the trainer for per-step logs.

```python
import wetrain
monitor = wetrain.attach(trainer)
```

**Read-only examples** · Run these from the root of the [same v0.1.4 checkout](#compare-protected-training).

Pick one pair of commands below. Each installs WeTrain and the framework from PyPI, then trains on CPU with locally generated data and weights.

- [PyTorch · AdamW](examples/quickstart_pytorch.py) runs 24 updates. Replay shows a norm limit of 6 would skip step 8.
  ```bash
  python -m pip install "wetrain[pytorch]==0.1.4"
  python examples/quickstart_pytorch.py
  ```
- [Hugging Face · BERT classification](examples/quickstart_hf.py) runs three updates and reports the last logged loss.
  ```bash
  python -m pip install "wetrain[huggingface]==0.1.4"
  python examples/quickstart_hf.py
  ```
- [TRL · SFTTrainer](examples/quickstart_trl.py) fine-tunes a tiny GPT-2 for two updates using a local tokenizer. Requires Python 3.11+.
  ```bash
  python -m pip install "wetrain[trl]==0.1.4"
  python examples/quickstart_trl.py
  ```
- [Lightning · gradient accumulation](examples/quickstart_lightning.py) turns six batches into three optimizer updates.
  ```bash
  python -m pip install "wetrain[lightning]==0.1.4"
  python examples/quickstart_lightning.py
  ```

**From observation to control** · Pass `log_path="run.wtflight.jsonl"` to `attach` to [record and replay a run](docs/integration-guide.md#observe-native-training). Observation happens after the update. To veto a step, use [protect](#compare-protected-training) or enforce the [gate in your own loop](#pytorch).

### When you need training control

| Your stack | First integration | What to verify |
| --- | --- | --- |
| PyTorch | [Gate before the optimizer](#pytorch) | Your loop skips the whole update |
| DDP | [Shared decision](docs/integration-guide.md#distributed-training-ddp-fsdp-nccl) | All ranks enter the same collective and honor its result |
| Hugging Face Trainer / TRL | [Trainer callback](examples/hf_trainer_wetrain_demo.py) | Start with LR writes disabled. A log callback runs too late to veto the previous step |
| Lightning / Keras | [Lightning](docs/integration-guide.md#pytorch-lightning) · [Keras](examples/keras_wetrain_demo.py) | Check hook timing and scheduler ownership |
| JAX / Optax | [JIT example](examples/optax_wetrain_demo.py) | Keep the compiled step in your framework |
| Custom trainer | [Bridge](docs/integration-guide.md#using-the-bridge-api) | Report metrics and honor stop signals |

For other stacks, see the `wetrain[keras]` and `wetrain[jax]` extras. [Check tested configurations and limits](docs/integration-support-matrix.md).

<details>
<summary>Set a step budget for Hugging Face Trainer with the Bridge API</summary>

For a configured `trainer` with a positive `max_steps`, add this before `trainer.train()`. For epoch-based training use the planned total number of optimizer steps. The bridge can request a stop when its step budget is reached.

```python
from wetrain import Experiment
from wetrain.integrations import build_hf_trainer_callback

bridge = Experiment("observe").goal(max_steps=trainer.args.max_steps).bridge()
callback = build_hf_trainer_callback(bridge, apply_learning_rate=False)
trainer.add_callback(callback)
```

</details>

<details>
<summary>Synchronize the PyTorch gate across workers</summary>

Create the barrier once per rank after process group initialization. In the loop replace the local `gate.evaluate` call, even on healthy ranks.

```python
from wetrain.governance import DistributedPreCommitBarrier, TorchDistributedBackend

barrier = DistributedPreCommitBarrier(gate, backend=TorchDistributedBackend())

# In the loop, before optimizer.step() on every rank
decision = barrier.evaluate_synchronized(step=step, local_metrics=metrics)
```

</details>

## Six CPU demos

Run `python -m wetrain demo NAME` with any demo name below. Use `--clean` to remove the fault or `--json` for raw results. These are controlled simulations. Expand a recording or open its static chart.

[Protect updates](#safety) · [Keep replicas aligned](#distributed) · [Recover](#recovery) · [Adapt LR](#adaptive-lr) · [Review proposals](#agent) · [Replay decisions](#replay)

### safety

Validation MSE fell from **2.957743** to **0.005607**. Restoring just the weight after the bad step gave **2.812438**.

<details>
<summary>safety · Watch step 8 and inspect AdamW state</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/safety.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/training-safety.svg">
  <img src="docs/assets/terminal/safety.gif" alt="python -m wetrain demo safety — Only the pre-update veto keeps the model weight moving toward 2 after the bad label at step 8" width="100%">
</picture>

[Watch GIF](docs/assets/terminal/safety.gif) · [Terminal log](docs/assets/terminal/safety.cast) · [Static chart](docs/assets/training-safety.svg)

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

### distributed

**What if only one worker sees NaN?** Two ranks run in memory. Only R1 reports a fault at step 3. Independent checks let R0 take an extra step, leaving a weight gap of 0.099501. A shared veto keeps the **final gap at zero**. See the [reproduction guide](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/README.md) for real two-process Gloo.

<details>
<summary>distributed · Watch the run and compare results</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/distributed.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/distributed.svg">
  <img src="docs/assets/terminal/distributed.gif" alt="python -m wetrain demo distributed — At step 3 independent ranks disagree, while both shared ranks skip." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/distributed.gif) · [Terminal log](docs/assets/terminal/distributed.cast) · [Static chart](docs/assets/distributed.svg)

</details>

### recovery

**Can you trust a checkpoint just because it loads?** The step 16 file still parses after its weight is altered. Verification falls back to step 8. A further 16 updates match the full restart’s weight, moments and counter with **8 fewer updates**.

<details>
<summary>recovery · Watch the run and compare results</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/recovery.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/recovery.svg">
  <img src="docs/assets/terminal/recovery.gif" alt="python -m wetrain demo recovery — Verified recovery matches the restart weight of 1.981599. Trusting the damaged file gives -4.157878." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/recovery.gif) · [Terminal log](docs/assets/terminal/recovery.cast) · [Static chart](docs/assets/recovery.svg)

</details>

### adaptive-lr

**Can a run recover from a learning rate that is too high?** On the same quadratic objective, ten SGD steps at 1.1 drive loss to 153.35. Through the bridge, `AdaptiveLRAgent` halves the rate at step 4 and reaches **1.19e-13**. A tuned fixed rate of 0.4 does slightly better.

<details>
<summary>adaptive-lr · Watch the run and compare results</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/adaptive-lr.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/adaptive-lr.svg">
  <img src="docs/assets/terminal/adaptive-lr.gif" alt="python -m wetrain demo adaptive-lr — Log loss diverges at 1.1 and converges with both the adaptive rate and a tuned constant." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/adaptive-lr.gif) · [Terminal log](docs/assets/terminal/adaptive-lr.cast) · [Static chart](docs/assets/adaptive-lr.svg)

</details>

### agent

**What rate should the host keep after a rejected proposal?** A script calls the MCP review tool in process. Two of four proposals exceed the allowed range. Keeping the last approved rates of 4e-5 and 2e-5 cuts **out-of-range changes from 2 to 0**. No LLM or live optimizer is involved.

<details>
<summary>agent · Watch the run and compare results</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/agent.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/agent.svg">
  <img src="docs/assets/terminal/agent.gif" alt="python -m wetrain demo agent — The shaded band marks the allowed rates. Proposals 2 and 4 are rejected." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/agent.gif) · [Terminal log](docs/assets/terminal/agent.cast) · [Static chart](docs/assets/agent.svg)

</details>

### replay

[Compare two KL thresholds](#test-a-policy-on-past-runs) on a six-step log. The first veto moves from step 5 to step 3.

<details>
<summary>replay · Watch the replay demo</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/replay.mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/replay.svg">
  <img src="docs/assets/terminal/replay.gif" alt="python -m wetrain demo replay — Replay skips steps 3 through 5. The original policy skips only step 5." width="100%">
</picture>

[Watch GIF](docs/assets/terminal/replay.gif) · [Terminal log](docs/assets/terminal/replay.cast) · [Static chart](docs/assets/replay.svg)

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

## Paper and experiment data

**[WeTrain: Decoupling an Agent-Native Training Control Plane from Heterogeneous Execution Engines](https://arxiv.org/abs/2612.45090)**

Xu Lin · [arXiv:2612.45090](https://arxiv.org/abs/2612.45090) · [PDF](https://arxiv.org/pdf/2612.45090) · [Hugging Face Papers](https://huggingface.co/papers/2612.45090)

[Archived PDF](https://github.com/isLinXu/WeTrain/releases/download/v0.1.0/main.pdf) · [Frozen experiments and reproduction guide](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/README.md) · [Two-GPU results](docs/experiments/WeTrain_TRL_NCCL_AND_AGENT_OUTER_LOOP_2026-12-26.md)

Use the v0.1.0 snapshot in a separate directory to verify the paper's numbers. The six CPU demos above only need the current package.

In a two-GPU fault injection experiment the maximum parameter gap fell from 4.61×10⁻⁵ to zero. In clean FSDP2 runs mean accuracy was 2.60 percentage points lower. Worker agreement and model quality need separate evaluation.

## Architecture

[![Figure 1. Adapters connect host frameworks to the WeTrain control kernel](docs/assets/architecture.png)](docs/assets/architecture.png)

The report tests 12 of the 19 adapter targets with proxy workloads. A pre-update veto requires a host hook that honors the decision. [Open the original vector figure ↗](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/paper/figures/fig1/1/picture.pdf)

Agents propose changes. An explicit `InterventionPolicy` limits writes, and the host applies supported actions. To let an agent adjust the learning rate, bind the optimizer and set bounds, a cooldown and a call budget. [See the Bridge recipe](docs/integration-guide.md#using-the-bridge-api).

## Project and documentation

| Item | Status |
| --- | --- |
| Version | v0.1.4 |
| Runtime | Python >= 3.10 |
| License | MIT |
| Tests | [Continuous integration](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml) |
| Best fit today | Local experiments, PyTorch/MLX runs, RLVR/post-training supervision, foreign-trainer integration |

Multi-node NCCL and DeepSpeed ZeRO stages 2/3 still need production validation. Runtime LoRA currently targets `nn.Linear`.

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

<details>
<summary>Development and validation</summary>

```bash
python -m pip install -e ".[dev]"
python scripts/validate_dev.py
python scripts/verify_foreign_trainers.py
python scripts/sync_docs.py --check
```

</details>
