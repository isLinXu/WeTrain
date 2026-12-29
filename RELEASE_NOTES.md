# WeTrain v0.1.3

[中文](https://github.com/isLinXu/WeTrain/blob/v0.1.3/RELEASE_NOTES.zh-CN.md) · [Integration guide](https://github.com/isLinXu/WeTrain/blob/v0.1.3/docs/integration-guide.md#observe-native-training) · [PyPI](https://pypi.org/project/wetrain/0.1.3/) · [Previous release](https://github.com/isLinXu/WeTrain/releases/tag/v0.1.2)

Run `python -m pip install wetrain==0.1.3` in your training environment. After creating a PyTorch optimizer, add two lines to record metrics in your existing loop.

```python
import wetrain
monitor = wetrain.attach(optimizer)
```

Pass `trainer` for Hugging Face Trainer, TRL SFTTrainer or Lightning. Train normally, then inspect `monitor.summary()` and call `monitor.detach()`. The summary distinguishes the current step from the last logged step. Observing updates leaves the host in charge of learning rates, checkpoints and stopping.

## Try the complete workflow

```bash
git clone --depth 1 --branch v0.1.3 https://github.com/isLinXu/WeTrain.git
cd WeTrain
python -m pip install "wetrain[pytorch]==0.1.3"
python examples/quickstart_pytorch.py --log-path run.wtflight.jsonl
wetrain-control replay run.wtflight.jsonl --max-grad-norm 6 --html-out report.html
```

All 24 AdamW steps execute. A norm limit of 6 would have skipped step 8. Use a fresh log path each time. Preventing a live update requires a check before the optimizer runs.

The [four CPU examples](https://github.com/isLinXu/WeTrain/blob/v0.1.3/README.md#frameworks) generate data and model weights locally. Tests compare monitored training against native runs, including sparse Trainer logs and Lightning gradient accumulation. The base installation still requires no training framework.
