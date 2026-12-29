# WeTrain v0.1.1

[中文](RELEASE_NOTES.zh-CN.md) · [Report](arxiv_repro/paper/main.pdf) · [Reproduction guide](arxiv_repro/README.md)

## Compatibility fixes in 0.1.1

- On Python 3.10, a shadow branch that exceeds its asynchronous deadline now reports a timeout separately from other execution errors.
- Static checking of the TRL callback no longer requires optional Transformers types. At runtime the callback still inherits TrainerCallback when importable and falls back to object otherwise.
- Test infrastructure only. JAX and Keras jobs install SciPy, the TensorFlow CPU 2.20 job pins NumPy 2.2.6, and runtime fixtures explicitly authorize their mutations. Base dependencies and default intervention permissions are unchanged.

WeTrain gives training agents a way to propose changes that the host trainer can check, apply and record. A trainer using the bridge keeps its optimizer, distributed loop and native checkpoints. Start with observation and opt into learning-rate changes through an explicit policy.

Install the package and run the first CPU demo. Use `wetrain demo --help` to list all six.

```bash
python -m pip install --upgrade wetrain==0.1.1
python -m wetrain demo safety
```

## What ships

- A pre-update gate and a distributed decision barrier. The host must honor the veto before the optimizer changes state.
- Policy checks for learning-rate proposals, an MCP server for agent tools, and flight logs for replay.
- One source tree for the report, 19 adapter contracts, archived measurements, per-problem scores and scripts to recompute key tables. Twelve targets use proxy workloads. A passing contract does not certify production deployments.
- Per-sample clipping and focal weighting, dashboard health checks and replay across multiple thresholds.
- An RLVR gate preset and adaptive KL and learning-rate controller. The [veRL supplement](docs/experiments/WeTrain_veRL_RLVR_Verification_2026-12-28.md) uses veRL primitives with Hugging Face generation. Run **python scripts/summarize_verl_runs.py** offline for 53 completed runs. Two further attempts are reported as crashes.

## Reproduce the report

Use a fresh Python 3.12 environment at the repository root. The package supports Python 3.10 and later.

```bash
python -m pip install -e ".[repro]"
python arxiv_repro/reproduce.py verify
python -m pip install torch
python arxiv_repro/reproduce.py cpu
python arxiv_repro/reproduce.py synthetic
```

After installation, verification reads local records. The CPU suite needs Gloo and loopback networking. The synthetic study needs no model download. Results go to `artifacts/report/`. Multi-GPU and cloud queues only preview jobs unless invoked with `--execute`.

## How to interpret the results

- In the AdamW moment fault test, the pre-update veto and a local loss-ratio check both reached 79.61% accuracy. Restoring only weights reached 31.95%.
- The [SmolLM2-135M repeat](arxiv_repro/archive/smollm2_mps_rerun.json) on Apple MPS matched all 16 archived AUROCs and six detection measures. At step 10, severity AUROC was 0.85. The healthy-step false-positive rate was 38%, so an alert alone is insufficient grounds to stop training. Mean monitor time excluding generation was 0.0286 ms on repeat and 0.2766 ms originally.
- On 64 held-out MATH-500 problems, the eight-step 4B curriculum arm averaged 5.99 percentage points above GRPO. Two of three seeds favored it. This release recomputes the recorded scores. The A800 and cloud studies were not retrained for packaging.

## Distribution

MIT license. This snapshot has no development history. Historical revisions in the report identify experiment provenance. Private checkpoints, API keys and full remote trajectories are excluded. Optional Tencent LKEAP examples read `WETRAIN_LKEAP_API_KEY` from the environment. See the [support matrix](docs/integration-support-matrix.md) for integration limits.
