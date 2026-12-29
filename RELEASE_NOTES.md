# WeTrain v0.1.1

[中文](RELEASE_NOTES.zh-CN.md) · [Report](https://github.com/isLinXu/WeTrain/releases/download/v0.1.0/main.pdf) · [Reproduction guide](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/README.md)

## Compatibility fixes in 0.1.1

- On Python 3.10, a shadow branch that exceeds its asynchronous deadline now reports a timeout separately from other execution errors.
- Static checking of the TRL callback no longer requires optional Transformers types. At runtime the callback still inherits TrainerCallback when importable and falls back to object otherwise.
- Test infrastructure only. JAX and Keras jobs install SciPy, the TensorFlow CPU 2.20 job pins NumPy 2.2.6, and runtime fixtures explicitly authorize their mutations. Base dependencies and default intervention permissions are unchanged.

**WeTrain is a training harness and runtime for teams that already have a training loop.** Keep your trainer, optimizer and checkpoints. Use WeTrain to test a rule before a run, enforce it during training and inspect each decision afterward.

Install the package and run the first CPU demo. Use `wetrain demo --help` to list all six.

```bash
python -m pip install --upgrade wetrain==0.1.1
python -m wetrain demo safety
```

## What ships

- A pre-update gate and a distributed decision barrier. The host must honor the veto before the optimizer changes state.
- Policy checks for learning-rate proposals, an MCP server for agent tools, and flight logs for replay.
- The paper archive stays in the v0.1.0 snapshot. Training queues and the PyTRIO example remain available in this release.
- Per-sample clipping and focal weighting, dashboard health checks and replay across multiple thresholds.
- An RLVR gate preset and adaptive KL and learning-rate controller. The [veRL supplement](docs/experiments/WeTrain_veRL_RLVR_Verification_2026-12-28.md) uses veRL primitives with Hugging Face generation. Run **python scripts/summarize_verl_runs.py** offline for 53 completed runs. Two further attempts are reported as crashes.

## How to interpret the results

- In the AdamW moment fault test, the pre-update veto and a local loss-ratio check both reached 79.61% accuracy. Restoring only weights reached 31.95%.
- The [SmolLM2-135M repeat](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/archive/smollm2_mps_rerun.json) on Apple MPS matched all 16 archived AUROCs and six detection measures. At step 10, severity AUROC was 0.85. The healthy-step false-positive rate was 38%, so an alert alone is insufficient grounds to stop training. Mean monitor time excluding generation was 0.0286 ms on repeat and 0.2766 ms originally.
- On 64 held-out MATH-500 problems, the eight-step 4B curriculum arm averaged 5.99 percentage points above GRPO. Two of three seeds favored it. The v0.1.0 snapshot recomputes the recorded scores. The A800 and cloud studies were not retrained for packaging.

## Distribution

MIT license. This snapshot has no development history. Historical revisions in the report identify experiment provenance. Private checkpoints, API keys and full remote trajectories are excluded. Optional Tencent LKEAP examples read `WETRAIN_LKEAP_API_KEY` from the environment. See the [support matrix](docs/integration-support-matrix.md) for integration limits.
