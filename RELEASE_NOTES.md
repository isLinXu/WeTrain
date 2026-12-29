# WeTrain v0.1.2

[中文](https://github.com/isLinXu/WeTrain/blob/v0.1.2/RELEASE_NOTES.zh-CN.md) · [PyPI](https://pypi.org/project/wetrain/0.1.2/) · [Paper](https://arxiv.org/abs/2612.45090)

**Which updates would a stricter rule skip?** Replay a CSV from your trainer on CPU and inspect each changed decision in a local HTML report. No model or GPU is required.

## Try it

[Download the sample CSV](https://islinxu.github.io/WeTrain/replay_updates.csv) and run these commands in the download directory with Python 3.10 or later.

```bash
python -m pip install --upgrade wetrain==0.1.2
python -m wetrain demo safety
wetrain-control replay replay_updates.csv --max-grad-norm 6 --html-out report.html
```

Open `report.html`. The original policy skipped step 5. A limit of 6 would also skip step 3. The comparison uses fixed observations. Measure the impact on quality in a separate training run.

## Other changes

- The gate, distributed checks and flight recorder now recognize non-finite PyTorch and NumPy scalars.
- Hugging Face Trainer callbacks handle native events. Binding a native optimizer no longer requires an optimizer node in the WeTrain graph.
- The CLI shows first-run examples, explains missing server dependencies and handles Windows drive paths in workload factories.

[CSV columns and KL replay](https://github.com/isLinXu/WeTrain/blob/v0.1.2/docs/integration-guide.md#offline-replay) · [All changes since v0.1.1](https://github.com/isLinXu/WeTrain/compare/v0.1.1...v0.1.2)
