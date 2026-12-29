# WeTrain v0.1.2 发布说明

[English](https://github.com/isLinXu/WeTrain/blob/v0.1.2/RELEASE_NOTES.md) · [PyPI](https://pypi.org/project/wetrain/0.1.2/) · [论文](https://arxiv.org/abs/2612.45090)

**收紧阈值后，会额外跳过哪些更新？** 从训练框架导出 CSV，在 CPU 上回放，再打开本地 HTML 报告逐步查看判断差异。无需下载模型或使用 GPU。

## 快速体验

[下载 CSV 样例](https://islinxu.github.io/WeTrain/replay_updates.csv)，在文件所在目录使用 Python 3.10 或更高版本运行以下命令。

```bash
python -m pip install --upgrade wetrain==0.1.2
python -m wetrain demo safety
wetrain-control replay replay_updates.csv --max-grad-norm 6 --html-out report.html
```

打开 `report.html`，原策略仅跳过第 5 步。把梯度范数上限设为 6 后，第 3 步也会被跳过。回放使用固定的历史观测值，模型质量变化仍需通过重训验证。

## 其他改进

- 更新前检查、跨进程同步和训练记录现在都能识别 PyTorch 与 NumPy 标量中的 NaN 和无穷值。
- 修复 Hugging Face Trainer 原生事件回调，允许直接绑定原生优化器，无需在 WeTrain 图中重复配置优化器节点。
- 命令行新增首次运行示例和服务依赖安装提示，工作负载工厂参数支持带 Windows 盘符的路径。

[CSV 列名与 KL 回放](https://github.com/isLinXu/WeTrain/blob/v0.1.2/docs/integration-guide.md#offline-replay) · [与 v0.1.1 的完整差异](https://github.com/isLinXu/WeTrain/compare/v0.1.1...v0.1.2)
