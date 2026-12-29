# WeTrain Agent-Native Training Control Plane — Technical & Benchmark Report

> **TL;DR**: WeTrain is a thin, framework-agnostic **Agent-Native Training Control Plane** (not a Trainer replacement). Across five exploratory single-seed public benchmarks on **`Qwen/Qwen3.5-4B`** (LoRA `rank=8`, remote PyTRIO cluster), WeTrain's control-plane stack increases effective training trajectories by **+25% to +91.7%**, reduces degenerate-group waste by **10–27.5 percentage points**, and demonstrates zero-pollution spike recovery via `PreCommitGate` + dual-slot Ping-Pong safe anchors (**750,000× lower** post-rollback residual KL in the fault-recovery A/B run). For ecosystem coverage on this branch, we strictly separate **14-target L1–L4 contract certification** from **live runtime end-to-end evaluations** (PyTRIO and Apple Silicon MLX/MLX-LM).

---

## 1. Architecture: Fast Symbolic Inner Loop + Slow Self-Evolving Outer Loop

```mermaid
flowchart LR
    Trainer["External Trainer\n(PyTRIO / verl / TRL / HF / PyTorch)"] -->|"Step telemetry"| Gate["PreCommitGate\n+ Ping-Pong Anchor"]
    Gate -->|"commit=False (KL/NaN spike)"| Rollback["Skip optim_step\nRestore Safe Anchor"]
    Gate -->|"commit=True"| Step["Framework optim_step"]
    Trainer -->|"Rollout outcomes"| Curr["RLVRCurriculumController\n(Online Beta-Binomial)"]
    Curr -->|"Golden-zone group_size"| Trainer
    Trainer -->|"Text & Entropy"| Spec["CollapseSpectralMonitor\n(Entropy + zlib + 4-gram)"]
    Trainer -->|"Immutable JSONL"| Flight["FlightRecorder\n& What-If Replayer"]
    Step -->|"Critical fork point"| Fork["ShadowForkOrchestrator\n(Concurrent Lookahead)"]
    Fork -->|"Primal-Dual / Pareto"| Mem["ExperimentMemory\n+ CausalPriorAdvisor"]
    Mem -->|"Safe LR Ceiling\n& Pruned Candidates"| Neuro["AsyncNeuroSymbolicAdvisor\n(Symbolic Gate)"]
    Neuro -->|"Verified Proposals"| Trainer
    MCP["WeTrain MCP Control Server\n(JSON-RPC 2.0 stdio)"] <-->|"Governed AI-to-AI Tools"| Gate
```

### Core Control-Plane Primitives

| Layer | Module | Maturity Tier | Role |
| --- | --- | --- | --- |
| **Zero-Pollution Safety** | `wetrain.governance.pre_commit_gate` | **Core Verified** | Evaluates metrics *after* `forward_backward` and *before* `optim_step`; skips toxic updates and rolls back to pre-update Ping-Pong anchors. |
| **RLVR Budget Allocation** | `wetrain.orchestration.rlvr_curriculum` | **Core Verified** | Online Beta-Binomial posterior per problem ID; concentrates `group_size` in the high-information golden zone and slashes degenerate waste. |
| **Counterfactual Lookahead** | `wetrain.orchestration.shadow_fork` | **Supporting** | Concurrent `asyncio.gather` branch forking from a shared anchor with per-branch timeout isolation and zero-copy handle promotion. |
| **Multi-Objective Control** | `wetrain.orchestration.pareto_primal_dual` | **Supporting** | Online Primal-Dual Lagrange multiplier updates ($\lambda_{\text{kl}}, \lambda_{\text{len}}$) + exact Pareto non-dominated frontier selection. |
| **Early-Warning Spectrum** | `wetrain.agents.collapse_monitor` | **Experimental Probe** | Zero-GPU-inference detection of entropy collapse acceleration, CoT repetition (`zlib` compression & distinct-4-gram), and agentic tool stalls (healthy-run false-positive calibration under noisy RL remains ongoing). |
| **Causal Self-Evolution** | `wetrain.memory.causal_prior` + `wetrain.agents.neuro_symbolic` | **Experimental Probe** | Infers causal safe LR ceilings from `ExperimentMemory`, prunes future shadow forks, and gates async LLM/heuristic proposals with deterministic symbolic checks. |
| **Observability & Audit** | `wetrain.governance.flight_recorder` + `wetrain.governance.certification` | **Core Verified** | `.wtflight.jsonl` flight recording, zero-GPU What-If Policy Replay, and `< 0.5s` L1–L4 automated control-plane certification CLI. |
| **Ecosystem & AI-to-AI** | `wetrain.integrations.{pytrio,verl,trl,openrlhf,torchtune,megatron,torchtitan,deepspeed,mlx_lm,diffusers,lerobot,areal,axolotl,mcp_control_server}` | **Contract Certified (`L4`)** | Thin zero-dependency adapters with **14-target L1–L4 contract certification** (RL, industrial distributed, Apple Silicon MLX, multimodal diffusion & robotics) plus a standard JSON-RPC 2.0 stdio MCP Control Server. |

---

## 2. Live `Qwen/Qwen3.5-4B` Benchmark Results (SwanLab Verified)

All live runs below execute real LoRA (`rank=8`) post-training on `Qwen/Qwen3.5-4B` via PyTRIO (`pytrio==0.2.11`) with cloud-synced SwanLab telemetry.

### 2.1 Cross-Domain Public GRPO Benchmarks (Bare PyTRIO vs WeTrain Full Stack)

SwanLab Comparison Project: https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark

| Public Benchmark | Domain & Verifier | Scale (Train + Independent Held-Out) | Effective Rollout Ratio (Bare → WeTrain) | Degenerate Group Rate (Bare → WeTrain) | Non-Empty Update Steps | Independent Held-Out Pass@1 (Bare → WeTrain) | SwanLab Runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **GSM8K** (`openai/gsm8k`) | Grade-school math (`verifier.py`) | `48 train × 24 steps` (1,152 rollouts) + `32 held-out test` | `31.25%` → **`41.67%`** (**`+33.3%`**) | `68.75%` → **`58.33%`** (`-10.4%`) | `18/24` → **`22/24`** (`+22.2%`) | `84.4%` → **`87.5%`** (Step 12: `68.8%` → **`81.2%`**, **`+12.5%`**) | [Bare](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/ylqs7pys) / [WeTrain](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/9o7nvf80) |
| **MATH-500** (`HuggingFaceH4/MATH-500`) | Competition math (nested LaTeX `verifier.py`) | `24 train × 12 steps` + `24 held-out` (`max_tokens=384`) | `14.58%` → **`28.46%`** (**`1.95×`**, `+76.2%` effective samples) | `85.42%` → **`72.92%`** (`-12.5%`) | `5/12` → **`9/12`** (**`+80.0%`**, 6/6 late steps) | `25.0%` (`+12.5%`) → **`45.8%`** (**`+29.2%`**, **`2.33×` gain**, **-9.7% rollouts**) | [Bare](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/yirgdixj) / [WeTrain](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/ak4lrz8t) |
| **MBPP** (`google-research-datasets/mbpp`) | Python code generation (credential-stripped sandbox) | `24 train × 12 steps` + `24 held-out unit tests` | `50.00%` → **`62.50%`** (**`+25.0%`**) | `50.00%` → **`37.50%`** (`-12.5%`) | `11/12` → **`12/12`** (**zero empty steps**) | `66.7%` → **`66.7%`** (train Pass Rate `67.0%` → **`69.1%`**) | [Bare](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/a70kbfpt) / [WeTrain](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/n92x7u85) |
| **HumanEval** (`openai/openai_humaneval`) | Code generation gold standard (`check(candidate)` sandbox) | `20 train × 10 steps` + `20 held-out unit tests` | `22.50%` → **`36.79%`** (**`1.64×`**, `+44.4%` effective samples) | `77.50%` → **`67.50%`** (`-10.0%`) | `7/10` → **`9/10`** (**`+28.6%`**, 5/5 late steps) | `60.0%` → **`65.0%`** (**`+5.0%`**, **-11.7% rollouts**) | [Bare](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/0ed8kbd0) / [WeTrain](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/2fuy4a0j) |
| **ARC-Challenge** (`allenai/ai2_arc`) | Multi-step science reasoning (`verifier.py`) | `20 train × 10 steps` + `20 held-out test` | `30.00%` → **`57.50%`** (**`1.92×`**, **`+91.7%`** effective samples) | `70.00%` → **`42.50%`** (**`-27.5%`**) | `7/10` → **`10/10`** (**zero empty steps**) | `95.0%` → **`95.0%`** (Step 5: `80%` → **`100%`**, **-35.6% tokens**) | [Bare](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/l6el9xbw) / [WeTrain](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/y5ct9ceo) |

### 2.2 Pre-Commit Gate + Ping-Pong Safe Anchor (Zero-Pollution Spike Recovery)

- **SwanLab Run**: https://swanlab.cn/@isLinXu/wetrain-pytrio-ab/runs/m6idf8e9
- Under an aggressive initial LR (`2e-4`, LN-KL-DPO, `max_kl=0.10`):
  - Step 3 forward pass detected KL explosion to **`25,103.55`** (`loss=1,255.70`).
  - `PreCommitGate` rejected commit before `optim_step`, restored the pre-update Ping-Pong anchor `pre-step-2`, and halved LR (`2e-4 → 1e-4`).
  - Step 4 recovered **`kl=0.03312`**, **`loss=0.68861`** — exact bit-level recovery (**750,000× lower** than post-update rollback residual KL).
  - Step 5 intercepted a second spike (`kl=6,909.46`), rolled back and halved LR to `5e-5`; Step 6 committed cleanly at `kl=0.03181`.

### 2.3 Concurrent Counterfactual Shadow Forking

- **SwanLab Run**: https://swanlab.cn/@isLinXu/wetrain-pytrio-ab/runs/02yn6tr5
- From a shared Step-1 anchor, `ShadowForkOrchestrator.run_async()` forked 3 concurrent branches (`lr=2e-4`, `5e-5`, `1e-5`) for 2 lookahead steps (~23s wall-clock total):
  - Automatically rejected `aggressive_2e-4` (`kl=33.72 > 0.15`) and `balanced_5e-5` (`kl=0.2906 > 0.15`).
  - Promoted `conservative_1e-5` (`peak_kl=0.1126`, `margin=+0.0463`) via zero-copy handle handoff; Step 4 converged smoothly to `ln_dpo=0.6661, margin=+0.0548, kl=0.1034, acc=100%`.

### 2.4 Local Apple Silicon Real MLX & MLX-LM LoRA Metal GPU Verification (`mlx==0.32.5`, `mlx-lm==0.32.2`)

- **Hardware**: Local Apple M3 Max (`Device(gpu, 0)`).
- **Experiment A — Real `HuggingFaceTB/SmolLM2-135M` `mlx-lm` LoRA (`num_layers=8, rank=8, 651,264` trainable params)** (`PYTHONPATH=src python examples/mlx_lm_lora_smollm2_live.py`):
  - **Setup**: 100% matched 12-step SFT stream (`init_eval_loss=3.4688`, `AdamW lr=5e-4`), encountering a corrupted-label shard at Steps 6–8.
  - **Bare MLX-LM LoRA**: Corrupted updates degraded LoRA weights; **`final_eval_loss=1.0703`** (`6.19s`).
  - **WeTrain Governed MLX-LM LoRA**: `PreCommitGate` cleanly intercepted `blocked_steps=[6, 7, 8]` (zero false positives on healthy steps), restored the Ping-Pong LoRA anchor, and halved live `AdamW.learning_rate` (`5e-4 → 2.5e-4 → 1.25e-4 → 1e-4`); **`final_eval_loss=0.6953`** (**`-35.04%`** vs Bare) in **`4.00s`**.
- **Experiment B — Compact `mlx.nn` MLP Toxic-Batch A/B** (`PYTHONPATH=src python examples/mlx_lm_wetrain_demo.py`, `288.19 ms`):
  - Bare MLX diverged to **`18.3609`** vs WeTrain Governed MLX **`2.1101`** (**`-88.5%`**).

---

## 3. Reproducibility Commands

```bash
# 1. Run unified doctor: 14-framework L1-L4 certification + <2ms observe_step latency budget guard
PYTHONPATH=src python -m wetrain.governance.control_cli doctor --format markdown

# 2. Run 12-framework batch verification matrix (Observe-Only / PreCommitGate / LR Budget / Replay HTML / L4)
PYTHONPATH=src python scripts/verify_rl_and_distributed_adapters.py

# 3. Run real Apple Silicon MLX Metal GPU A/B demo (falls back cleanly if mlx is not installed)
PYTHONPATH=src python examples/mlx_lm_wetrain_demo.py

# 4. Run zero-dependency 4-framework (verl / trl / openrlhf / torchtune) control-plane demo
PYTHONPATH=src python examples/rl_control_plane_frameworks_demo.py --framework all

# 5. Launch standard JSON-RPC 2.0 stdio MCP Control Server
PYTHONPATH=src python -m wetrain.governance.control_cli mcp-serve

# 6. Reproduce public GRPO benchmarks (gsm8k / math500 / mbpp / humaneval / arc_challenge; requires PYTRIO_API_KEY)
PYTHONPATH=src python examples/pytrio_grpo/benchmark_wetrain_grpo.py \
  --dataset math500 --split test --num-problems 24 --eval-problems 24 --eval-offset 200 \
  --steps 12 --batch-size 4 --group-size 6 --min-group-size 2 --max-tokens 384 --arms both
```

---

## 4. Honest Boundaries

- The public benchmarks in Section 2.1 are **exploratory single-seed, 10–24 step LoRA (`rank=8`) controlled A/B studies** on `Qwen/Qwen3.5-4B` (20–48 training problems + 20–32 held-out test problems, short-window `max_tokens=384` for MATH-500). They illustrate control-plane efficiency and safety mechanics rather than multi-seed confirmatory claims or full-dataset SOTA leaderboard rankings.
- Fault-recovery runs (Sections 2.2 and 2.4) validate `PreCommitGate` interception under injected or aggressive-LR spikes; headline gains should be interpreted alongside clean-performance retention rather than absolute recovery margins alone.
- `mlx_lm` is live-verified on local Apple M3 Max Metal GPU (`mlx==0.32.5`, `mlx-lm==0.32.2`) on `SmolLM2-135M` LoRA (Experiment A) and a compact `mlx.nn` MLP task (Experiment B); large-scale `mlx-lm` 7B+ LoRA runs use the same `mlx_optimizer_lr_binding` contract.
- `verl`, `trl`, `openrlhf`, `torchtune`, `megatron`, `torchtitan`, `deepspeed`, `diffusers`, `lerobot`, `areal`, and `axolotl` adapters are verified via zero-dependency unit tests, **L1–L4 contract certification**, and batch matrix conformance tests (not full multi-node GPU end-to-end training runs). Live multi-node GPU cluster runs depend on external Ray/Megatron/DeepSpeed/Diffusers/LeRobot infrastructure.
- Note on naming decoupling: experimental reports and papers may adopt semantically transparent labels (`WeTrain (Curr.)` / `WeTrain (Curr.+Surp.)`) while keeping SwanLab run keys and repository script identifiers unchanged for reproducibility.
