# WeTrain v0.1.4

[中文](https://github.com/isLinXu/WeTrain/blob/v0.1.4/RELEASE_NOTES.zh-CN.md) · [CPU examples](https://github.com/isLinXu/WeTrain/blob/v0.1.4/README.md#compare-protected-training) · [API](https://github.com/isLinXu/WeTrain/blob/v0.1.4/docs/API_REFERENCE.md#trainingguard) · [PyPI](https://pypi.org/project/wetrain/0.1.4/)

WeTrain can now skip a bad batch before AdamW updates weights and moments. Existing `wetrain.attach` calls stay read-only. Run `python -m pip install wetrain==0.1.4` in your training environment and add two lines after creating the optimizer.

```python
import wetrain
guard = wetrain.protect(optimizer, max_grad_norm=10.0, lr_factor=0.5)
```

- Pass `trainer` for HF Trainer, TRL SFTTrainer or Lightning. Train as usual, inspect `guard.summary()` and call `guard.detach()`.
- The default veto checks for NaN and infinity. The example adds an upper norm bound and temporary LR scaling. Recovery uses 50%, 75%, then 100% of each group's scheduled rate.
- Optional `rollback=True` snapshots parameters and optimizer state before each write. It can undo a non-finite update at the cost of additional memory and computation.

## Reproduce the comparison

```bash
git clone --depth 1 --branch v0.1.4 https://github.com/isLinXu/WeTrain.git
cd WeTrain
python -m pip install "wetrain[pytorch]==0.1.4"
python examples/protect_pytorch.py
```

Each of the four offline CPU examples injects a NaN gradient at step 2 of 5. The unguarded fault corrupts the weights and AdamW state. The protected run retains four finite updates. Each example also injects infinity into the first moment after a write to test rollback.

Use a single process, full precision and one native SGD, Adam or AdamW optimizer. Lightning requires automatic optimization. The guard checks gradients after any trainer clipping. Global step, scheduler, data and RNG can advance on a rejected step. See the [integration guide](https://github.com/isLinXu/WeTrain/blob/v0.1.4/docs/integration-guide.md#protect-native-training) for the recovery boundary.
