# TRL GRPO Multi-GPU NCCL Pre-Commit & Outer-Loop LLM Agent Evaluation (2026-12-26)

Hardware: **2 × NVIDIA A800-SXM4-80GB** (NV8), PyTorch `2.12.0+cu130`, TRL `1.9.0`, Transformers `5.24.1`, Accelerate `1.16.0`.
[Published numeric records](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/archive/observations.json) cover 16 completed TRL attempts plus the base evaluation and 72 SFT runs. See the [reproduction guide](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/README.md) for the archived launchers.

---

## 1. Experiment A — Unmodified TRL `GRPOTrainer` × {FSDP2, DDP} × NCCL (17 attempts)

- Script: `scripts/verify_trl_grpo_nccl_precommit.py` / `scripts/run_trl_nccl_queue.sh`
- Model / task: `Qwen2.5-0.5B-Instruct`, GSM8K train (60 steps, `lr=2e-6`, `beta=0`, `per_device_batch=32`, `num_generations=8`, BF16), evaluated greedy on GSM8K test (`n=500`, base = **26.4%**).
- Attachment: WeTrain `DistributedPreCommitBarrier` attached solely through `TrainerCallback.on_pre_optimizer_step` (`max_grad_norm=4.0`).
- Faults injected on rank 1 at steps `[15, 30, 45]` after clipping and before `optimizer.step()`:
  - `noise`: unit-variance Gaussian noise added to local gradients.
  - `nan`: single `NaN` written to one local gradient element.

| Mode | Arm | Fault | Seeds | GSM8K (%) | Last-10 Train Reward | Vetoed (TPR / FPR) | Split Steps | Max Rank \|Δw\| | Barrier (ms/step) | Non-finite |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| FSDP2 | Bare | None | 3 | 49.13 ± 0.12 | 0.543 | — | 0 | sharded | — | 0 |
| FSDP2 | WeTrain | None | 3 | 46.53 ± 1.22 | 0.562 | 0/180 (0%) | 0 | sharded | 9.31 | 0 |
| FSDP2 | Bare | Noise | 3 | 47.40 ± 0.69 | 0.536 | — | 0 | sharded | — | 0 |
| FSDP2 | WeTrain | Noise | 3 | 49.40 ± 1.40 | 0.504 | 9/9 (100%) / 0% | 0 | sharded | 9.14 | 0 |
| FSDP2 | Bare | NaN | 1 | Failed, stderr unavailable | — | — | — | sharded | — | — |
| FSDP2 | WeTrain | NaN | 1 | 48.40 | — | 3/3 (100%) / 0% | 0 | sharded | 8.20 | 0 |
| DDP | Bare | Noise | 1 | 44.40 | — | — | 0 | `9.91e-5` | — | 0 |
| DDP | Independent | Noise | 1 | 44.80 | — | 3/3 | **3/3** | `4.61e-5` | 0.015 | 0 |
| DDP | WeTrain | Noise | 1 | 45.40 | — | 3/3 (100%) / 0% | **0** | **`0.0`** | 14.60 | 0 |

Key observations:
1. The ungated FSDP2 NaN attempt did not finish. The gated run vetoed all three injections and scored 48.40%.
2. DDP independent vetoes disagreed on 3/3 injected steps. The largest final parameter difference was 4.61e-5 with independent vetoes and zero with the shared decision. This check covers parameters only.
3. Barrier latency ranged from 8.20 to 9.31 ms in FSDP2 and reached 14.60 ms in DDP. Norm collection took another 30.62 ms in gated DDP. All arms measured norms.
4. Clean FSDP2 had zero vetoes in 180 steps. Last-ten-step mean reward rose from 0.543 to 0.562 while greedy accuracy fell from 49.13% to 46.53%.

---

## 2. Experiment B — Outer-Loop LLM Agent via Live MCP stdio (72 runs)

- Scripts: `scripts/agent_outer_loop_benchmark.py`, `scripts/hf_openai_server.py`, `scripts/run_agent_outer_loop_queue.sh`, `scripts/run_agent_clamp_followup.sh`.
- Setup: GPU 1 served `Qwen2.5-7B-Instruct` (BF16, greedy); GPU 0 ran `Qwen2.5-0.5B-Instruct` GSM8K SFT (300 steps, batch 16, answer-token loss). Every 25 steps (11 decisions/run), the controller chooses `hold`, `set_lr`, or `rollback` (model + AdamW state of best held-out NLL anchor).
- Governance envelope: `[1e-8, 1e-4]`, `max_relative_lr_ratio=2.5`, via live JSON-RPC 2.0 stdio `wetrain_propose_governed_lr`.
- Evaluation: held-out NLL (`n=128`) and GSM8K greedy accuracy (`n=200`), 3 seeds (`0, 1, 2`) per scenario × arm.

| Scenario | Arm | Held-out NLL | GSM8K Acc (%) | Actions (h / lr / rb) | Rejected | Clamped |
|---|---|---:|---:|---:|---:|---:|
| `lr_high` (3e-4) | `none` | 1.0471 ± 0.0105 | 3.83 ± 0.76 | 11.0 / 0.0 / 0.0 | 0 | 0 |
| `lr_high` (3e-4) | `rule` | **0.5980 ± 0.0057** | **13.83 ± 3.21** | 6.3 / 4.7 / 0.0 | 0 | 0 |
| `lr_high` (3e-4) | `random` | 1.2209 ± 0.1499 | 2.17 ± 1.61 | 9.3 / 0.0 / 1.7 | 0 | 0 |
| `lr_high` (3e-4) | `llm_governed` (hard-reject) | 1.0762 ± 0.0223 | 2.67 ± 0.29 | 10.3 / 0.0 / 0.7 | **19** | 0 |
| `lr_high` (3e-4) | `llm_governed_clamp` | 0.6546 ± 0.0129 | 10.83 ± 3.21 | 7.3 / 3.0 / 0.7 | 7 | 7 |
| `lr_high` (3e-4) | `llm_ungoverned` | 0.6443 ± 0.0743 | 13.00 ± 3.77 | 8.0 / 2.3 / 0.7 | 0 | 0 |
| `lr_low` (3e-8) | `none` | 0.5809 ± 0.0003 | 35.00 ± 1.80 | 11.0 / 0.0 / 0.0 | 0 | 0 |
| `lr_low` (3e-8) | `rule` | 0.5809 ± 0.0003 | **36.17 ± 2.75** | 11.0 / 0.0 / 0.0 | 0 | 0 |
| `lr_low` (3e-8) | `random` | 0.5742 ± 0.0425 | 34.33 ± 1.44 | 5.0 / 4.3 / 1.7 | 0 | 0 |
| `lr_low` (3e-8) | `llm_governed` (hard-reject) | 0.5708 ± 0.0175 | 34.17 ± 1.26 | 10.7 / 0.3 / 0.0 | 1 | 0 |
| `lr_low` (3e-8) | `llm_governed_clamp` | 0.5725 ± 0.0189 | 35.67 ± 1.04 | 10.0 / 1.0 / 0.0 | 2 | 2 |
| `lr_low` (3e-8) | `llm_ungoverned` | **0.5135 ± 0.0589** | 32.00 ± 3.91 | 9.3 / 1.7 / 0.0 | 0 | 0 |
| `corrupt` ([100,150)) | `none` | 0.4773 ± 0.0005 | 28.33 ± 1.26 | 11.0 / 0.0 / 0.0 | 0 | 0 |
| `corrupt` ([100,150)) | `rule` | **0.4648 ± 0.0012** | **31.67 ± 2.52** | 8.3 / 2.7 / 0.0 | 0 | 0 |
| `corrupt` ([100,150)) | `random` | 0.4982 ± 0.0579 | 26.67 ± 11.02 | 1.7 / 6.3 / 3.0 | 0 | 0 |
| `corrupt` ([100,150)) | `llm_governed` (hard-reject) | 0.5608 ± 0.0736 | 18.50 ± 8.23 | 7.0 / 2.7 / 1.3 | 3 | 0 |
| `corrupt` ([100,150)) | `llm_governed_clamp` | 0.5083 ± 0.0659 | 26.50 ± 11.26 | 7.0 / 3.3 / 0.7 | 6 | 6 |
| `corrupt` ([100,150)) | `llm_ungoverned` | 0.4710 ± 0.0072 | 30.83 ± 2.36 | 9.0 / 1.0 / 1.0 | 0 | 0 |
| `healthy` (1e-5) | `none` | 0.4743 ± 0.0012 | 28.67 ± 2.02 | 11.0 / 0.0 / 0.0 | 0 | 0 |
| `healthy` (1e-5) | `rule` | **0.4603 ± 0.0021** | **33.83 ± 2.57** | 8.7 / 2.3 / 0.0 | 0 | 0 |
| `healthy` (1e-5) | `random` | 0.4979 ± 0.0508 | 24.83 ± 7.01 | 3.7 / 5.7 / 1.7 | 0 | 0 |
| `healthy` (1e-5) | `llm_governed` (hard-reject) | 0.4730 ± 0.0023 | 30.67 ± 4.37 | 10.7 / 0.3 / 0.0 | 0 | 0 |
| `healthy` (1e-5) | `llm_governed_clamp` | 0.4731 ± 0.0017 | 31.00 ± 5.77 | 10.7 / 0.3 / 0.0 | 0 | 0 |
| `healthy` (1e-5) | `llm_ungoverned` | 0.4734 ± 0.0023 | 32.00 ± 3.61 | 10.7 / 0.3 / 0.0 | 0 | 0 |

Key findings:
1. The strict client recorded 23 rejected proposals out of 33 including retries. At 3e-4 even the largest permitted decrease leaves 1.2e-4, above the ceiling of 1e-4.
2. After rejection the follow-up client allowed bounded steps toward the envelope, temporarily relaxing the absolute ceiling. Mean high-rate accuracy rose from 2.67% to 10.83%.
3. The plateau rule achieved the highest mean accuracy in all four scenarios. It bypassed MCP, so comparisons mix proposal quality and permissions.

---

## 3. Barrier Scaling Microbenchmark (`scripts/benchmark_barrier_scaling.py`, 500 iters, 50 warmup)

| Backend | `world_size` | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Gloo (CPU loopback) | 2 | 0.68 | 0.70 | 0.74 | 0.81 | 2.78 |
| Gloo (CPU loopback) | 4 | 1.00 | 1.02 | 1.11 | 1.22 | 1.52 |
| Gloo (CPU loopback) | 8 | 1.77 | 1.78 | 1.94 | 2.15 | 8.61 |
| Gloo (CPU loopback) | 16 | 3.30 | 3.35 | 3.65 | 4.03 | 8.41 |
| Gloo (CPU loopback) | 32 | 10.12 | 7.41 | 34.34 | 36.22 | 47.35 |
| NCCL (2×A800) | 2 | 5.61 | 6.59 | 7.78 | 9.42 | 17.12 |

Takeaway: Gloo `all_gather_object` scales nearly linearly from `ws=2` to `ws=16` (`0.68 → 3.30 ms`, `<4.03 ms` p99). At `ws=32`, single-node p95 jumps to `34.34 ms` due to pickle/GIL and loopback jitter, motivating a fixed-size tensor `all_reduce(MAX)` path for ≥32-rank deployments.

---

## 4. Production Code Update

- Added opt-in `clamp_to_safe_bounds: bool = False` to `SymbolicGatePolicy` in `src/wetrain/agents/neuro_symbolic.py` (default `False` preserves existing hard-rejection behavior).
- Added unit tests `test_neuro_symbolic_clamped_directional_gating_prevents_deadlock` in `tests/unit/test_causal_prior_and_neuro_symbolic.py` (**6/6 passed** together with `test_mcp_control_server.py`).
- Prepared `scripts/composite_fault_agent_benchmark.py` for stronger OpenAI-compatible API agents (`AGENT_BASE_URL` / `AGENT_API_KEY` / `AGENT_MODEL`).
