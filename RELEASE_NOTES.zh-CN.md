# WeTrain v0.1.4

[English](https://github.com/isLinXu/WeTrain/blob/v0.1.4/RELEASE_NOTES.md) · [CPU 对照](https://github.com/isLinXu/WeTrain/blob/v0.1.4/README.zh-CN.md#训练保护对照实验) · [API](https://github.com/isLinXu/WeTrain/blob/v0.1.4/docs/API_REFERENCE.md#trainingguard) · [PyPI](https://pypi.org/project/wetrain/0.1.4/)

现在可以在 AdamW 写入权重和动量前跳过异常批次。现有 `wetrain.attach` 调用保持只读。在已有训练环境中执行 `python -m pip install wetrain==0.1.4`，创建优化器后加两行即可启用保护。

```python
import wetrain
guard = wetrain.protect(optimizer, max_grad_norm=10.0, lr_factor=0.5)
```

- HF Trainer、TRL SFTTrainer 和 Lightning 传入 `trainer`。照常训练，用 `guard.summary()` 检查结果，结束后用 `guard.detach()` 移除保护。
- 默认拦截 NaN 和无穷大。示例额外设置范数上限和临时学习率调整。异常后按每个参数组原定学习率的 50%、75%、100% 逐步恢复。
- `rollback=True` 在每次写入前保存快照，若更新后出现非有限值，可还原参数和优化器状态。此选项会增加内存和计算开销。

## 复现实验

```bash
git clone --depth 1 --branch v0.1.4 https://github.com/isLinXu/WeTrain.git
cd WeTrain
python -m pip install "wetrain[pytorch]==0.1.4"
python examples/protect_pytorch.py
```

四个离线 CPU 示例都在 5 次更新中的第 2 步注入 NaN 梯度。未保护组的权重和 AdamW 状态出现非有限值。保护组保留 4 次有效更新。每个示例还分别验证了更新后损坏一阶动量时如何恢复。

适用于单进程、全精度、单个原生 SGD、Adam 或 AdamW。Lightning 需要自动优化。保护检查的是框架裁剪后的梯度。跳步时，训练步数、调度器、数据位置和随机数状态仍可能前进。详见[接入指南](https://github.com/isLinXu/WeTrain/blob/v0.1.4/docs/integration-guide.md#protect-native-training)。
