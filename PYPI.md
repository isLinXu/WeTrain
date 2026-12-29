# WeTrain · Training Harness & Runtime

**WeTrain is a training harness and runtime for teams that already have a training loop.** Keep your trainer, optimizer and checkpoints. Use WeTrain to test a rule before a run, enforce it during training and inspect each decision afterward.

- **For developers** · One worker sees a NaN. Should every worker skip the update? With a shared veto, replicas stay in sync. If a checkpoint is damaged, you can resume from a verified one and avoid repeating earlier work.
- **For researchers** · Would a different threshold have caught the problem sooner? Replay two rules on the same recorded steps before spending GPU time on another run. Replay compares decisions. Only a new run can measure the effect on model quality.

The **harness** lets you inject faults and compare against a baseline. The **runtime** checks proposed changes against your policy at each supported hook. Your trainer applies the decision.

## Try it on CPU

Python 3.10 or later. These six offline simulations need no model downloads or GPU.

```bash
python -m pip install wetrain
python -m wetrain demo safety
python -m wetrain demo distributed
python -m wetrain demo recovery
python -m wetrain demo adaptive-lr
python -m wetrain demo agent
python -m wetrain demo replay
```

The safety demo injects a bad label at step 8. Compare the validation error after a pre-update veto with the error after a weight-only rollback. Append `--clean` to remove the fault or `--json` to inspect the results.

For PyTorch workloads, install the appropriate PyTorch build separately. The [v0.1.0 snapshot](https://github.com/isLinXu/WeTrain/tree/v0.1.0/arxiv_repro/) preserves the paper experiments.

[Interactive demos](https://islinxu.github.io/WeTrain/#demos) · [Source and demos](https://github.com/isLinXu/WeTrain) · [中文](https://github.com/isLinXu/WeTrain/blob/main/README.zh-CN.md) · [Integration guide](https://github.com/isLinXu/WeTrain/blob/main/docs/integration-guide.md) · [Technical report](https://github.com/isLinXu/WeTrain/releases/download/v0.1.0/main.pdf)
