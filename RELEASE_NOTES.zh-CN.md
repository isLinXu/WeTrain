# WeTrain v0.1.3

[English](https://github.com/isLinXu/WeTrain/blob/v0.1.3/RELEASE_NOTES.md) · [接入指南](https://github.com/isLinXu/WeTrain/blob/v0.1.3/docs/integration-guide.md#observe-native-training) · [PyPI](https://pypi.org/project/wetrain/0.1.3/) · [上一版](https://github.com/isLinXu/WeTrain/releases/tag/v0.1.2)

在已有训练环境中运行 `python -m pip install wetrain==0.1.3`。创建 PyTorch 优化器后加两行，就能在原有训练循环中记录指标。

```python
import wetrain
monitor = wetrain.attach(optimizer)
```

使用 Hugging Face Trainer、TRL SFTTrainer 或 Lightning 时传入 `trainer`。照常训练，用 `monitor.summary()` 查看训练步数、最近一次记录指标的步数和具体数值，用 `monitor.detach()` 移除监控。学习率、检查点和停止条件仍由训练框架管理。

## 从训练到回放

```bash
git clone --depth 1 --branch v0.1.3 https://github.com/isLinXu/WeTrain.git
cd WeTrain
python -m pip install "wetrain[pytorch]==0.1.3"
python examples/quickstart_pytorch.py --log-path run.wtflight.jsonl
wetrain-control replay run.wtflight.jsonl --max-grad-norm 6 --html-out report.html
```

AdamW 实际执行了全部 24 步。打开报告可以看到，梯度范数阈值设为 6 时，规则会跳过第 8 步。每次运行请使用新日志路径。要在训练中拦截更新，需在优化器执行前检查。

[四个 CPU 示例](https://github.com/isLinXu/WeTrain/blob/v0.1.3/README.zh-CN.md#框架接入) 在本地生成数据和初始权重。自动化测试对照接入前后的训练结果，覆盖 Trainer 稀疏日志和 Lightning 梯度累积。基础安装仍不依赖训练框架。
