# WeTrain

WeTrain lets training agents inspect metrics and propose bounded changes while the host framework controls the training loop, optimizer and checkpoints. A pre-update gate can reject a faulty step when the host exposes and honors a veto.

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

For PyTorch workloads, install the appropriate PyTorch build separately. Clone the repository to access the research scripts and archived evaluations.

[Interactive demos](https://islinxu.github.io/WeTrain/#demos) · [Source and demos](https://github.com/isLinXu/WeTrain) · [中文](https://github.com/isLinXu/WeTrain/blob/main/README.zh-CN.md) · [Integration guide](https://github.com/isLinXu/WeTrain/blob/main/docs/integration-guide.md) · [Technical report](https://github.com/isLinXu/WeTrain/blob/main/arxiv_repro/paper/main.pdf)
