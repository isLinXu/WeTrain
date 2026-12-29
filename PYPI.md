# WeTrain · Training Harness & Runtime

**A gradient spikes. Should you skip the update?** WeTrain lets you compare policies on recorded steps and check a proposed update before it changes AdamW’s weights and momentum. Your training loop, optimizer and checkpoints stay with your framework.

Try the safety demo twice. With a bad label at step 8, restoring the weight alone leaves the optimizer’s first moment pointing the wrong way. A pre-update veto preserves both. On clean data the three approaches agree.

## Try it on CPU

Python 3.10 or later. These six offline simulations need no model downloads or GPU.

```bash
python -m pip install --upgrade wetrain
python -m wetrain demo safety
python -m wetrain demo safety --clean
python -m wetrain demo distributed
python -m wetrain demo recovery
python -m wetrain demo adaptive-lr
python -m wetrain demo agent
python -m wetrain demo replay
```

The replay demo compares two KL limits on the same six observations. The stricter policy skips steps 3 and 4 in addition to step 5. Append `--json` to inspect the results. Only retraining can establish an effect on model quality.

## Compare policies on a CSV

[Download the six-step CSV](https://islinxu.github.io/WeTrain/replay_updates.csv) and run these commands in its directory with WeTrain 0.1.2 or later.

```bash
wetrain-control replay replay_updates.csv --max-grad-norm 6 --html-out report.html
wetrain-control replay replay_updates.csv --max-grad-norm 10 --format json
```

Open `report.html` to see why the limit of 6 would skip step 3 in addition to step 5. A limit of 10 matches the original decisions. Replace the sample with your own `step,grad_norm,committed` columns. If you omit `committed`, the baseline assumes every recorded step ran. See the [offline replay guide](https://github.com/isLinXu/WeTrain/blob/v0.1.2/docs/integration-guide.md#offline-replay) to map a different metric name.

For PyTorch workloads, install the appropriate PyTorch build separately. The [v0.1.0 snapshot](https://github.com/isLinXu/WeTrain/tree/v0.1.0/arxiv_repro/) preserves the paper experiments.

[Interactive demos](https://islinxu.github.io/WeTrain/#demos) · [Source and demos](https://github.com/isLinXu/WeTrain) · [中文](https://github.com/isLinXu/WeTrain/blob/main/README.zh-CN.md) · [Integration guide](https://github.com/isLinXu/WeTrain/blob/main/docs/integration-guide.md) · [arXiv](https://arxiv.org/abs/2612.45090) · [Hugging Face Papers](https://huggingface.co/papers/2612.45090)
