# WeTrain · Training Harness & Runtime

[![PyPI](https://img.shields.io/pypi/v/wetrain?color=0073b7&label=PyPI&cacheSeconds=300)](https://pypi.org/project/wetrain/) [![Python](https://img.shields.io/pypi/pyversions/wetrain.svg)](https://pypi.org/project/wetrain/) [![CI](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml)
[![arXiv 2612.45090](https://img.shields.io/badge/arXiv-2612.45090-B31B1B.svg)](https://arxiv.org/abs/2612.45090) [![Hugging Face Papers](https://img.shields.io/badge/Hugging%20Face-Papers-FFD21E.svg)](https://huggingface.co/papers/2612.45090)

[English](README.md) · [在线演示](https://islinxu.github.io/WeTrain/?lang=zh#demos) · [PyTorch](#pytorch) · [策略回放](#在历史数据上试规则) · [框架接入](#框架接入) · [六个演示](#六个-cpu-演示) · [论文](#论文与实验数据)

**别让一个坏批次影响后面的每一步。** 一次 NaN 梯度就可能同时写坏权重和 AdamW 的动量。WeTrain 在优化器更新前检查梯度，让你能跳过这一步，继续用原来的训练循环、调度器和检查点。

### 两行开启训练保护

在已有训练环境中运行 `python -m pip install wetrain==0.1.4`，从 [PyPI](https://pypi.org/project/wetrain/0.1.4/) 安装 WeTrain。创建优化器后加两行即可开启保护。只想先看指标？可选[只读监控](#只读监控)。

```python
import wetrain
guard = wetrain.protect(optimizer, max_grad_norm=10.0, lr_factor=0.5)
```

使用 **Hugging Face Trainer、TRL 或 Lightning** 时，把 `optimizer` 换成 `trainer`，在 `train()` 或 `fit()` 前接入。照常训练，调用 `guard.summary()` 查看记录，用 `guard.detach()` 移除保护。[运行四个框架的对照示例](#训练保护对照实验)

| CPU 上尝试 5 次更新 | 保留的 AdamW 更新 | 最终权重与动量 |
| --- | ---: | --- |
| 正常训练 | 5 | 全部有限 |
| 第 2 步注入 NaN | 5 | 出现非有限值 |
| 同样的 NaN，开启保护 | 4 | 全部有限 |

四个示例都在 AdamW 写入前清空了异常梯度。按上面的配置，随后三次有效更新分别使用各参数组当步原定学习率的 **50% → 75% → 100%**。范数阈值 10 只作演示。单独调用 `wetrain.protect(optimizer)` 只拦截 NaN 和无穷大，保持原学习率。

### 只读监控

同一版本也支持只读监控。创建 PyTorch 优化器后调用 `attach`，训练过程保持不变。

```python
import wetrain
monitor = wetrain.attach(optimizer)
```

用 **Hugging Face Trainer、TRL 或 Lightning** 时，把 `optimizer` 换成 `trainer`。照常训练，用 `monitor.summary()` 查看步数和最近的指标，用 `monitor.detach()` 移除监控。默认只读，保留原有学习率、停止条件和检查点设置。[按框架运行真实 CPU 示例](#框架接入)

### 先看一次故障

没有现成的训练任务也能体验。跑两次，比较同一条规则遇到错误标签和正常数据时的表现。六个 CPU 演示只需 Python 3.10+，无需安装训练框架或下载模型。

```bash
python -m pip install --upgrade wetrain
python -m wetrain demo safety
python -m wetrain demo safety --clean
```

**看第 8 步。** 一个错误标签让 AdamW 的一阶动量反向。只恢复权重，错误还留在优化器里。跳过整步，权重和动量都能保住。换成干净数据后，三组的最终验证均方误差均为 0.000423。

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/impact.mobile.zh-CN.svg">
  <img src="docs/assets/impact.zh-CN.svg" width="100%" alt="第 8 步注入错误标签。拦截异常更新后，最终验证均方误差从 2.957743 降至 0.005607。">
</picture>

曲线来自合成回归，图下方三项来自另外三个独立的 CPU 演示。[查看数值和终端实录](#safety)。

**为什么要接入 WeTrain？** 一条 `if` 就能拦住这次异常。真正需要验证的是多卡能否一致执行，以及同一条规则还会拦下哪些更新。

- **开发者** · 一张卡发现 NaN，其他卡还会继续更新吗？用 [Runtime](#pytorch) 在更新前检查，再[同步各卡的决定](#框架接入)，避免部分副本多走一步。
- **研究者** · 阈值收紧后，会额外跳过哪些步骤？用 [Harness](#在历史数据上试规则) 在同一份记录上比较两套规则，先定位分歧，再用重训检验模型质量。

## 训练保护对照实验

先获取与 PyPI 版本匹配的示例脚本。已有 v0.1.4 源码的用户可直接进入项目根目录。

```bash
git clone --depth 1 --branch v0.1.4 https://github.com/isLinXu/WeTrain.git
cd WeTrain
```

任选下表一行，依次执行两条命令。每个示例对两种故障分别运行三组真实训练，比较正常、故障未保护和故障受保护时的结果。模型和数据在本地生成。

| 框架 | 从 PyPI 安装 | 运行 CPU 对照 |
| --- | --- | --- |
| [PyTorch · AdamW](examples/protect_pytorch.py) | `python -m pip install "wetrain[pytorch]==0.1.4"` | `python examples/protect_pytorch.py` |
| [HF Trainer · BERT](examples/protect_hf.py) | `python -m pip install "wetrain[huggingface]==0.1.4"` | `python examples/protect_hf.py` |
| [TRL · SFTTrainer，Python 3.11+](examples/protect_trl.py) | `python -m pip install "wetrain[trl]==0.1.4"` | `python examples/protect_trl.py` |
| [Lightning · 梯度累积](examples/protect_lightning.py) | `python -m pip install "wetrain[lightning]==0.1.4"` | `python examples/protect_lightning.py` |

**梯度正常，更新后才出错怎么办？** 四个示例还会在更新后把 AdamW 的一阶动量改成无穷大。开启 `rollback=True` 会同时还原这一步之前的参数和优化器状态。每次写入前都需要额外快照，数据位置、模型缓冲区、调度器和随机数状态不会回退。

适用于单进程、全精度、原生 SGD、Adam 或 AdamW。Lightning 需使用单优化器自动优化。若框架先裁剪梯度，保护检查的是**裁剪后的梯度**。拦截后框架步数和调度器仍可能前进。自己管理循环时，可按 `guard.last_committed` 决定是否推进调度器。以上实验只验证故障后状态是否完好，不能据此推断精度提升。[接入方法与限制](docs/integration-guide.md#protect-native-training)

## PyTorch

在已安装 PyTorch 的环境中直接运行。这个单进程示例使用真实的 AdamW 优化器。WeTrain 返回判断结果，训练循环通过 `if decision.commit` 决定是否更新。

```python
import torch
from wetrain.governance import PreCommitGate, PreCommitGatePolicy

weight = torch.nn.Parameter(torch.zeros(()))
optimizer = torch.optim.AdamW([weight], lr=0.1)
gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=6.0))

for step in range(1, 25):
    optimizer.zero_grad()
    target = -50.0 if step == 8 else 2.0
    loss = (weight - target).square()
    loss.backward()

    metrics = {"loss": loss.item(), "grad_norm": weight.grad.norm().item()}
    decision = gate.evaluate(step=step, metrics=metrics)
    if decision.commit:
        optimizer.step()
    else:
        print("Skipped", step, decision.triggers)

print(round(weight.item(), 4))
```

预期只跳过第 **8** 步，最终权重为 **1.933**，目标值为 2。把 `6.0` 改为 `200.0`，异常更新就会通过，最终权重降至 **0.4618**。

**换成你的模型时**，先记录正常批次上的判断，根据实际梯度范数选阈值。传入本次更新所有梯度的整体范数。使用混合精度时先反缩放，在梯度累积结束、裁剪之前检查。跳过更新后清空梯度，按更新计步的调度器只在实际更新后推进。

## 在历史数据上试规则

**收紧 KL 上限，会额外跳过哪些更新？** 在相同的六个观测值上，两套策略在第 3、4 步产生分歧，第 5 步都会拒绝。

```bash
python -m wetrain demo replay
python -m wetrain demo replay --max-kl 1
```

把列表换成你记录的 KL 值即可。以下代码使用 PyPI 版本就能运行，无需 GPU。

```python
from wetrain.governance import PreCommitGate, PreCommitGatePolicy

trace = [0.01, 0.04, 0.25, 0.60, 1.40, 0.05]
for limit in (1.0, 0.1):
    gate = PreCommitGate(PreCommitGatePolicy.for_rlvr(max_kl=limit))
    skipped = []
    for step, kl in enumerate(trace, 1):
        if not gate.evaluate(step=step, metrics={"kl": kl}).commit:
            skipped.append(step)
    print(limit, skipped)  # 1.0 [5] then 0.1 [3, 4, 5]
```

回放固定了观测序列。要验证精度是否提高，仍需用相同的训练预算和独立评测集重新训练。

**已有训练日志？** 从 v0.1.2 起，安装 PyPI 包即可在本地对比两套策略。先[下载六步 CSV 样例](https://islinxu.github.io/WeTrain/replay_updates.csv)，在文件所在目录运行以下命令。

```bash
wetrain-control replay replay_updates.csv --max-grad-norm 6 --html-out report.html
wetrain-control replay replay_updates.csv --max-grad-norm 10 --format json
```

打开 `report.html`，第 3 步的梯度范数为 8.3，原策略放行，上限为 6 的新规则会跳过。两者都跳过第 5 步。把上限改成 10，六步的判断就完全一致。

换成自己的 `step,grad_norm,committed` 三列即可。省略 `committed` 时，基线假设所有记录的更新都已执行。[列名映射与日志格式](docs/integration-guide.md#offline-replay)

## 框架接入

在 `trainer.train()` 或 Lightning 的 `trainer.fit(...)` 前加入这两行。Hugging Face 和 TRL 沿用原有日志频率。想逐步看指标，可在构造训练器时设置 `logging_steps=1`。

```python
import wetrain
monitor = wetrain.attach(trainer)
```

**只读示例** · 使用[同一份 v0.1.4 示例脚本](#训练保护对照实验)，在项目根目录运行。

任选下面一组命令，从 PyPI 安装 WeTrain 和对应框架，再用 CPU 训练模型。数据和初始权重都在本地生成。

- [PyTorch · AdamW](examples/quickstart_pytorch.py) 跑 24 步，回放显示阈值 6 会拦下第 8 步。
  ```bash
  python -m pip install "wetrain[pytorch]==0.1.4"
  python examples/quickstart_pytorch.py
  ```
- [Hugging Face · BERT 分类](examples/quickstart_hf.py) 跑 3 步，查看最后记录的损失。
  ```bash
  python -m pip install "wetrain[huggingface]==0.1.4"
  python examples/quickstart_hf.py
  ```
- [TRL · SFTTrainer](examples/quickstart_trl.py) 用本地分词器微调小型 GPT-2，更新 2 次。需要 Python 3.11+。
  ```bash
  python -m pip install "wetrain[trl]==0.1.4"
  python examples/quickstart_trl.py
  ```
- [Lightning · 梯度累积](examples/quickstart_lightning.py) 每两个批次更新一次，6 个批次对应 3 次更新。
  ```bash
  python -m pip install "wetrain[lightning]==0.1.4"
  python examples/quickstart_lightning.py
  ```

**从观察到干预** · 给 `attach` 传入 `log_path="run.wtflight.jsonl"` 可[保存日志并离线回放](docs/integration-guide.md#observe-native-training)。观察发生在更新后，不能拦截当前步。要在参数变化前拦截，可用 [protect](#训练保护对照实验) 或在[自己的循环中调用检查](#pytorch)。

### 需要控制训练时

| 训练环境 | 接入入口 | 先确认什么 |
| --- | --- | --- |
| PyTorch | [更新前检查](#pytorch) | 跳过整个优化器步骤 |
| DDP | [同步决定](docs/integration-guide.md#distributed-training-ddp-fsdp-nccl) | 每个进程按相同顺序参加集合通信并执行结果 |
| Hugging Face Trainer / TRL | [Trainer 回调](examples/hf_trainer_wetrain_demo.py) | 先关闭学习率写回。日志回调无法阻止已经发生的更新 |
| Lightning / Keras | [Lightning](docs/integration-guide.md#pytorch-lightning) · [Keras](examples/keras_wetrain_demo.py) | 回调时机和调度器由谁管理 |
| JAX / Optax | [JIT 示例](examples/optax_wetrain_demo.py) | 保留框架原有的编译步骤 |
| 自定义训练器 | [Bridge](docs/integration-guide.md#using-the-bridge-api) | 上报指标并响应停止信号 |

其他框架可按需安装 `wetrain[keras]` 或 `wetrain[jax]`。[查看实测环境与兼容性边界](docs/integration-support-matrix.md)。

<details>
<summary>用 Bridge 为 Hugging Face Trainer 设置步数预算</summary>

如果已有 `trainer` 且设置了正数 `max_steps`，在 `trainer.train()` 前加入下面的代码。按 epoch 训练时，改用计划的优化器总步数。Bridge 达到步数预算时可请求停止训练。

```python
from wetrain import Experiment
from wetrain.integrations import build_hf_trainer_callback

bridge = Experiment("observe").goal(max_steps=trainer.args.max_steps).bridge()
callback = build_hf_trainer_callback(bridge, apply_learning_rate=False)
trainer.add_callback(callback)
```

</details>

<details>
<summary>让各卡执行同一个决定</summary>

初始化进程组后，各进程分别创建一次屏障。循环中用集体判断替换本地 `gate.evaluate`，即使本卡正常也要参加。

```python
from wetrain.governance import DistributedPreCommitBarrier, TorchDistributedBackend

barrier = DistributedPreCommitBarrier(gate, backend=TorchDistributedBackend())

# In the loop, before optimizer.step() on every rank
decision = barrier.evaluate_synchronized(step=step, local_metrics=metrics)
```

</details>

## 六个 CPU 演示

运行 `python -m wetrain demo 名称`，将名称替换为下方任一演示名称。加 `--clean` 移除故障，加 `--json` 获取原始结果。以下为受控模拟，展开可看实录和静态图。

[更新保护](#safety) · [多卡一致性](#distributed) · [故障恢复](#recovery) · [自动调学习率](#adaptive-lr) · [Agent 审核](#agent) · [策略回放](#replay)

### safety

验证均方误差从 **2.957743** 降至 **0.005607**。出错后仅恢复权重，误差仍为 **2.812438**。

<details>
<summary>safety · 查看第 8 步实录、动量变化和阈值实验</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/safety.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/training-safety.zh-CN.svg">
  <img src="docs/assets/terminal/safety.gif" alt="python -m wetrain demo safety — 第 8 步出现错误标签后，只有更新前否决组的权重继续接近目标 2" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/safety.gif) · [原始终端记录](docs/assets/terminal/safety.cast) · [静态图](docs/assets/training-safety.zh-CN.svg)

三组都从零拟合 `y = 2x`。第 8 步的梯度范数为 101.38，两组保护策略的阈值均为 6。

| 处理方式 | AdamW 更新次数 | 第 8 步一阶动量 | 最终权重（目标 2） | 验证均方误差 ↓ |
|---|---:|---:|---:|---:|
| 直接更新 | 24 | −1.733 → 8.578 | 0.4618 | 2.957743 |
| 更新后只恢复权重 | 24 | −1.733 → 8.578 | 0.5000 | 2.812438 |
| **WeTrain 更新前否决** | **23** | **−1.733 → −1.733** | **1.9330** | **0.005607** |

**看第 8 步的动量。** 只恢复权重时，动量已经反向。WeTrain 的 `PreCommitGate` 否决更新后，训练循环跳过整个优化器步骤，保留权重、两个动量和步数。下表中的命令可以帮助你判断阈值是否合适。

| 在 `python -m wetrain demo safety` 后追加 | 预期结果 |
|---|---|
| `--clean` | 移除故障，三组误差均为 0.000423，零否决。 |
| `--max-grad-norm 200` | 阈值过高，错误更新通过，三组结果相同。 |
| `--clean --max-grad-norm 1` | 阈值过低，正常梯度也被拒绝。 |
| `--json` | 输出每一步的权重、最终误差、故障步动量和干预原因。 |

[演示源码](src/wetrain/cli/safety_demo.py)在本机实时计算标量回归结果。这个例子说明干预时机如何影响优化器状态，不能据此推算大模型精度或节省的 GPU 小时。单进程里，一个正确的阈值判断也能拦截这次故障。

</details>

### distributed

**一个进程发现 NaN，其他进程也该跳步吗？** 内存中模拟两个进程，第 3 步只有 R1 报告异常。各自判断会让 R0 多更新一次，权重相差 0.099501。共享决策让双方都跳过这一步，**最终差值为零**。真实双进程 Gloo 测试见[复现指南](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/README.zh-CN.md)。

<details>
<summary>distributed · 查看终端实录和对比图</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/distributed.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/distributed.zh-CN.svg">
  <img src="docs/assets/terminal/distributed.gif" alt="python -m wetrain demo distributed — 独立决策时第 3 步一方更新、一方跳过。共享决策时两方都跳过。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/distributed.gif) · [原始终端记录](docs/assets/terminal/distributed.cast) · [静态图](docs/assets/distributed.zh-CN.svg)

</details>

### recovery

**最新的检查点能读出来，状态就可靠吗？** 第 16 步文件中的权重被改坏，直接加载会得到错误结果。校验失败后退回第 8 步，再做 16 次更新，最终权重、两个动量和计数器与完整重跑一致，**少重算 8 步**。

<details>
<summary>recovery · 查看终端实录和对比图</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/recovery.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/recovery.zh-CN.svg">
  <img src="docs/assets/terminal/recovery.gif" alt="python -m wetrain demo recovery — 校验后恢复和从头重跑的最终权重都是 1.981599，直接加载损坏文件得到 −4.157878。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/recovery.gif) · [原始终端记录](docs/assets/terminal/recovery.cast) · [静态图](docs/assets/recovery.zh-CN.svg)

</details>

### adaptive-lr

**初始学习率过高，还能把训练救回来吗？** 在同一二次损失上运行 10 步 SGD。固定学习率 1.1 使损失升至 153.35。`AdaptiveLRAgent` 通过 Bridge 从第 4 步起将学习率减半，损失降至 **1.19e-13**。事先调好的固定值 0.4 略优。

<details>
<summary>adaptive-lr · 查看终端实录和对比图</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/adaptive-lr.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/adaptive-lr.zh-CN.svg">
  <img src="docs/assets/terminal/adaptive-lr.gif" alt="python -m wetrain demo adaptive-lr — 对数损失曲线显示固定高学习率发散，自适应学习率和调优固定值都收敛。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/adaptive-lr.gif) · [原始终端记录](docs/assets/terminal/adaptive-lr.cast) · [静态图](docs/assets/adaptive-lr.zh-CN.svg)

</details>

### agent

**Agent 提议越界时，优化器应该用哪个值？** 脚本在进程内调用 MCP 审核工具。四次提案中两次越界，分别保留上次批准的 4e-5 和 2e-5，**越界采用次数从 2 降到 0**。演示不连接大模型或真实优化器。

<details>
<summary>agent · 查看终端实录和对比图</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/agent.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/agent.zh-CN.svg">
  <img src="docs/assets/terminal/agent.gif" alt="python -m wetrain demo agent — 绿色区域为允许范围，第二次和第四次提案越界，保留上次批准值。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/agent.gif) · [原始终端记录](docs/assets/terminal/agent.cast) · [静态图](docs/assets/agent.zh-CN.svg)

</details>

### replay

在同一份六步记录上[比较两个 KL 阈值](#在历史数据上试规则)，首次拒绝从第 5 步提前到第 3 步。

<details>
<summary>replay · 查看回放演示</summary>

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/replay.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/replay.zh-CN.svg">
  <img src="docs/assets/terminal/replay.gif" alt="python -m wetrain demo replay — 回放在第 3、4、5 步否决，原策略只在第 5 步否决。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/replay.gif) · [原始终端记录](docs/assets/terminal/replay.cast) · [静态图](docs/assets/replay.zh-CN.svg)

</details>

<details>
<summary>重新生成图表和终端实录</summary>

[查看五组实验实现](src/wetrain/cli/control_demos.py) · [图表生成脚本](scripts/render_demo_charts.py)

返回仓库根目录，运行 `python scripts/render_demo_charts.py` 可重新计算并绘制全部图表。加上 `--check` 只核对结果，不改写文件。

在 macOS 或 Linux 的仓库根目录运行。录制器使用伪终端执行六条命令并保存带时间戳的 asciicast v2 文件。只有生成 GIF 需要 Pillow，运行 Demo 不需要。以下命令会更新本地录制文件。

```bash
python -m pip install Pillow
python scripts/record_demo_gifs.py
```

只重新渲染已有记录时加 `--mode render`。可用 `--font /path/to/mono.ttf` 指定等宽字体。

</details>

## 论文与实验数据

**[WeTrain: Decoupling an Agent-Native Training Control Plane from Heterogeneous Execution Engines](https://arxiv.org/abs/2612.45090)**

Xu Lin · [arXiv:2612.45090](https://arxiv.org/abs/2612.45090) · [PDF](https://arxiv.org/pdf/2612.45090) · [Hugging Face Papers](https://huggingface.co/papers/2612.45090)

[存档 PDF](https://github.com/isLinXu/WeTrain/releases/download/v0.1.0/main.pdf) · [实验快照与中文复现指南](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/README.zh-CN.md) · [双卡实验记录](docs/experiments/WeTrain_TRL_NCCL_AND_AGENT_OUTER_LOOP_2026-12-26.md)

论文实验保存在 v0.1.0 的固定快照中。要核对论文数字，请在独立目录使用该版本。上面的六个 CPU 演示只需安装当前版本。

双卡故障注入实验中，最大参数差从 4.61×10⁻⁵ 降为零。无故障的 FSDP2 对照实验中，平均准确率低了 2.60 个百分点。进程保持一致和模型精度提升是两个需要分别验证的问题。

## 架构

[![论文图 1 · 宿主框架通过适配器连接 WeTrain 控制内核](docs/assets/architecture.png)](docs/assets/architecture.png)

19 个适配目标中，12 个使用代理负载验证。更新前否决需要宿主提供相应钩子并执行决策。 [查看原始矢量图 ↗](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/paper/figures/fig1/1/picture.pdf)

Agent 提议修改，`InterventionPolicy` 限制写入范围，宿主执行支持的动作。要让 Agent 调整学习率，需绑定优化器并设置上下限、冷却期和调用次数。[查看 Bridge 示例](docs/integration-guide.md#using-the-bridge-api)。

## 项目与文档

| 项目 | 状态 |
| --- | --- |
| 版本 | v0.1.4 |
| 运行环境 | Python >= 3.10 |
| License | MIT |
| 测试 | [持续集成](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml) |
| 当前最适合 | 本地实验、PyTorch/MLX 训练、RLVR/后训练监督、外部框架集成 |

多机 NCCL 与 DeepSpeed ZeRO Stage 2/3 尚需生产验证。运行时 LoRA 目前仅针对 `nn.Linear`。

[发布说明](RELEASE_NOTES.zh-CN.md)

| 文档 | 用途 |
| --- | --- |
| [API](docs/API_REFERENCE.md) | 完整 API 参考与契约 |
| [框架接入](docs/integration-guide.md) | 外部框架接入指南 |
| [支持范围](docs/integration-support-matrix.md) | CI 覆盖、条件式测试与边界 |
| [接口分层](docs/public-api-surface.md) | 稳定 API 分层与平铺 shim 收敛策略 |
| [教程](docs/TUTORIAL.md) | 入门教程 |
| [服务部署](docs/server-deployment.md) | REST/WebSocket 服务部署 |
| [RLVR](docs/experiments/WeTrain_Control_Plane_Benchmark_Report.md) | 真实 RLVR 基准报告与 SwanLab 链接 |
| [TRL / MCP](docs/experiments/WeTrain_TRL_NCCL_AND_AGENT_OUTER_LOOP_2026-12-26.md) | 2×A800 TRL NCCL、屏障扩展曲线与 72 组 LLM 外环 MCP 评测 |
| [AGENTS.md](AGENTS.md) / [CLAUDE.md](CLAUDE.md) / [Skill](.cursor/skills/wetrain/SKILL.md) | 面向编码 Agent 的仓库约定 |

<details>
<summary>展开支持的算子</summary>

内置 execution spec 导出与重建覆盖以下受限子集；自定义模块、loss、optimizer、scheduler 和 map-style 数据集可通过 `Torch*CodecRegistry` 扩展。外部 Trainer 优先使用 Bridge 路径。

| 类别 | 支持 |
| --- | --- |
| Modules | `Linear`, `ReLU`, `Tanh`, `Sigmoid`, `LeakyReLU`, `GELU`, `ELU`, `SiLU`, `Hardtanh`, `Identity`, `Dropout`, `Embedding`, `Flatten`, `LayerNorm`, `Conv1d`, `Conv2d`, `Conv3d`, `BatchNorm1d`, `BatchNorm2d`, `MaxPool1d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Sequential` |
| Optimizers | `SGD`, `Adam`, `AdamW` |
| Schedulers | `StepLR`, `CosineAnnealingLR`, `ReduceLROnPlateau` |
| Loss functions | `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `BCEWithLogitsLoss`, `BCELoss`, `CrossEntropyLoss`, `NLLLoss`, `KLDivLoss` |
| Dataset export | `TensorDataset` |
| Runtime LoRA | `nn.Linear` modules |

</details>

<details>
<summary>开发和验证</summary>

```bash
python -m pip install -e ".[dev]"
python scripts/validate_dev.py
python scripts/verify_foreign_trainers.py
python scripts/sync_docs.py --check
```

</details>
