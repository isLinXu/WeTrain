# WeTrain · Training Harness & Runtime

[![PyPI](https://img.shields.io/pypi/v/wetrain.svg?label=PyPI&cacheSeconds=300)](https://pypi.org/project/wetrain/) [![Python](https://img.shields.io/pypi/pyversions/wetrain.svg)](https://pypi.org/project/wetrain/) [![CI](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml)

[![arXiv 2612.45090](https://img.shields.io/badge/arXiv-2612.45090-B31B1B.svg)](https://arxiv.org/abs/2612.45090) [![Hugging Face Papers](https://img.shields.io/badge/Hugging%20Face-Papers-FFD21E.svg)](https://huggingface.co/papers/2612.45090)

[English](README.md) · [中文](README.zh-CN.md) · [论文 PDF](https://arxiv.org/pdf/2612.45090) · [接入](docs/integration-guide.md) · [**交互演示 ↗**](https://islinxu.github.io/WeTrain/?lang=zh#demos) · [架构](#架构)

**WeTrain 是一套训练实验工具与运行时（Training Harness & Runtime）。** 保留你现有的训练框架、优化器和检查点。训练前先模拟故障，训练中按规则拦截异常，结束后可以回看每一步为什么被放行或跳过。

- **开发者** · 只有一张卡出现 NaN，其他卡还在更新怎么办？让所有进程一起跳过这一步，避免模型副本越跑越不一致。遇到损坏的检查点，可以从上一个验证通过的位置恢复，少跑已经做过的计算。
- **研究者** · 如果把阈值调低，能提前几步发现问题？用同一段训练记录回放两套规则，先筛选值得花 GPU 时间重跑的方案。回放能比较决策，最终精度仍需重新训练验证。

**Harness** 用来注入故障、设置基线、做对照实验。**Runtime** 在训练框架提供的控制点检查操作是否被允许，再由框架执行。

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/impact.mobile.zh-CN.svg">
  <img src="docs/assets/impact.zh-CN.svg" width="100%" alt="第 8 步注入错误标签。拦截异常更新后，最终验证均方误差从 2.957743 降至 0.005607。">
</picture>

上图来自合成回归实验。下方三项分别来自进程协同模拟、检查点恢复和 Agent 权限演示，箭头从基线指向启用保护后的结果。

## 快速开始

Python 3.10+ · CPU · [v0.1.1](https://github.com/isLinXu/WeTrain/releases/tag/v0.1.1)

本次修复 Python 3.10 下影子分支的异步超时处理，并改进 TRL 回调的类型检查。升级请运行 `python -m pip install --upgrade wetrain`。

从 [PyPI](https://pypi.org/project/wetrain/) 安装即可运行六个离线演示，无需 GPU 或下载模型。

### safety

```bash
python -m pip install wetrain
python -m wetrain demo safety
```

模拟回归中，跳过第 8 步错误标签引发的更新，验证均方误差从 **2.957743 降至 0.005607**。

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/safety.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/training-safety.zh-CN.svg">
  <img src="docs/assets/terminal/safety.gif" alt="python -m wetrain demo safety — 第 8 步出现错误标签后，只有更新前否决组的权重继续接近目标 2" width="100%">
</picture>

仅恢复权重时，AdamW 动量仍受错误标签影响。WeTrain 在权重和动量改变前否决这次更新。

[查看 GIF](docs/assets/terminal/safety.gif) · [原始终端记录](docs/assets/terminal/safety.cast)

<details>
<summary>safety · 静态对比图</summary>

![第 8 步出现错误标签后，只有更新前否决组的权重继续接近目标 2](docs/assets/training-safety.zh-CN.svg)

</details>

<details>
<summary>查看动量、误差和阈值实验</summary>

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

## 六个 CPU 实验，直接看效果

[更新保护](#safety) · [多卡一致性](#distributed) · [故障恢复](#recovery) · [自动调学习率](#adaptive-lr) · [Agent 审核](#agent) · [策略回放](#replay)

安装后无需额外依赖。也可在源码仓库中进入 `src` 目录免安装运行。将 `safety` 换成下方小节名。加 `--clean` 测试正常输入，或加 `--json` 导出结果。安装后可直接运行 `wetrain demo <名称>`。

实验使用受控输入，离线运行。GIF 为本地实录，已放慢播放。小屏默认展示结果，点**查看 GIF** 可看完整过程。

### distributed

**一个进程发现 NaN，其他进程也该跳步吗？** 内存中模拟两个进程，第 3 步只有 R1 报告异常。各自判断会让 R0 多更新一次，权重相差 0.099501。共享决策让双方都跳过这一步，**最终差值为零**。真实双进程 Gloo 测试见[复现指南](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/README.zh-CN.md)。

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/distributed.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/distributed.zh-CN.svg">
  <img src="docs/assets/terminal/distributed.gif" alt="python -m wetrain demo distributed — 独立决策时第 3 步一方更新、一方跳过。共享决策时两方都跳过。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/distributed.gif) · [原始终端记录](docs/assets/terminal/distributed.cast)

<details>
<summary>distributed · 静态对比图</summary>

![独立决策时第 3 步一方更新、一方跳过。共享决策时两方都跳过。](docs/assets/distributed.zh-CN.svg)

</details>

### recovery

**最新的检查点能读出来，状态就可靠吗？** 第 16 步文件中的权重被改坏，直接加载会得到错误结果。校验失败后退回第 8 步，再做 16 次更新，最终权重、两个动量和计数器与完整重跑一致，**少重算 8 步**。

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/recovery.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/recovery.zh-CN.svg">
  <img src="docs/assets/terminal/recovery.gif" alt="python -m wetrain demo recovery — 校验后恢复和从头重跑的最终权重都是 1.981599，直接加载损坏文件得到 −4.157878。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/recovery.gif) · [原始终端记录](docs/assets/terminal/recovery.cast)

<details>
<summary>recovery · 静态对比图</summary>

![校验后恢复和从头重跑的最终权重都是 1.981599，直接加载损坏文件得到 −4.157878。](docs/assets/recovery.zh-CN.svg)

</details>

### adaptive-lr

**初始学习率过高，还能把训练救回来吗？** 在同一二次损失上运行 10 步 SGD。固定学习率 1.1 使损失升至 153.35。`AdaptiveLRAgent` 通过 Bridge 从第 4 步起将学习率减半，损失降至 **1.19e-13**。事先调好的固定值 0.4 略优。

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/adaptive-lr.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/adaptive-lr.zh-CN.svg">
  <img src="docs/assets/terminal/adaptive-lr.gif" alt="python -m wetrain demo adaptive-lr — 对数损失曲线显示固定高学习率发散，自适应学习率和调优固定值都收敛。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/adaptive-lr.gif) · [原始终端记录](docs/assets/terminal/adaptive-lr.cast)

<details>
<summary>adaptive-lr · 静态对比图</summary>

![对数损失曲线显示固定高学习率发散，自适应学习率和调优固定值都收敛。](docs/assets/adaptive-lr.zh-CN.svg)

</details>

### agent

**Agent 提议越界时，优化器应该用哪个值？** 脚本在进程内调用 MCP 审核工具。四次提案中两次越界，分别保留上次批准的 4e-5 和 2e-5，**越界采用次数从 2 降到 0**。演示不连接大模型或真实优化器。

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/agent.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/agent.zh-CN.svg">
  <img src="docs/assets/terminal/agent.gif" alt="python -m wetrain demo agent — 绿色区域为允许范围，第二次和第四次提案越界，保留上次批准值。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/agent.gif) · [原始终端记录](docs/assets/terminal/agent.cast)

<details>
<summary>agent · 静态对比图</summary>

![绿色区域为允许范围，第二次和第四次提案越界，保留上次批准值。](docs/assets/agent.zh-CN.svg)

</details>

### replay

**如果换一个 KL 上限，哪一步会最先受到影响？** 在同一份六步合成日志上把上限从 1.0 降至 0.1，首次否决从第 5 步**提前到第 3 步**。加上 `--max-kl 1` 可还原原策略。回放只比较历史决策，不能预测重训精度或节省的 GPU 时间。

<picture>
  <source media="(max-width: 740px)" srcset="docs/assets/replay.mobile.zh-CN.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/replay.zh-CN.svg">
  <img src="docs/assets/terminal/replay.gif" alt="python -m wetrain demo replay — 回放在第 3、4、5 步否决，原策略只在第 5 步否决。" width="100%">
</picture>

[查看 GIF](docs/assets/terminal/replay.gif) · [原始终端记录](docs/assets/terminal/replay.cast)

<details>
<summary>replay · 静态对比图</summary>

![回放在第 3、4、5 步否决，原策略只在第 5 步否决。](docs/assets/replay.zh-CN.svg)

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

## 架构

[![论文图 1 · 宿主框架通过适配器连接 WeTrain 控制内核](docs/assets/architecture.png)](docs/assets/architecture.png)

19 个适配目标中，12 个使用代理负载验证。更新前否决需要宿主提供相应钩子并执行决策。 [查看原始矢量图 ↗](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/paper/figures/fig1/1/picture.pdf)

<details>
<summary>查看组件关系</summary>

```text
Experiment / TorchExperiment / GenericTrainingBridge
    -> Runtime state, graph, memory, checkpoints, artifacts
        -> AgentOrchestrator
            -> RuntimeBlackboard + coordination strategy
                -> MutationHandler / RuntimeMutationProvider
                    -> backend mutation, governed state transition
```

Agent 不会拿到完整 `Runtime`。决策阶段读取隔离状态快照，执行阶段严格通过受治理的 `MutationProvider` 写回。`Experiment`、`Goal`、`GenericTrainingBridge` 等核心 API 无需 PyTorch 即可导入；torch 相关符号按需懒加载。

</details>

## 接入自己的训练循环

使用 [Bridge](docs/integration-guide.md) 接入时，训练框架继续管理训练循环、优化器和检查点。

先记录正常训练的梯度范数，再根据分布选阈值。下面是单进程 PyTorch 的接入位置，假设每批更新一次。示例阈值仅适用于上面的演示。请先安装 WeTrain 和 PyTorch。

<details>
<summary>运行 PyTorch 示例</summary>

```python
import torch
from wetrain.governance import PreCommitGate, PreCommitGatePolicy

# Replace this setup with your model, optimizer, loss and batches.
model = torch.nn.Linear(1, 1, bias=False)
torch.nn.init.zeros_(model.weight)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
loss_fn = torch.nn.MSELoss()
loader = [
    (torch.tensor([[1.0]]), torch.tensor([[-50.0 if i == 8 else 2.0]]))
    for i in range(1, 25)
]

gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=6.0))
for step, (x, y) in enumerate(loader, start=1):
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    norm = torch.nn.utils.get_total_norm(grads)
    metrics = {"grad_norm": norm.item(), "loss": loss.item()}
    decision = gate.evaluate(step=step, metrics=metrics)
    if not decision.commit:
        print("Skipped", step, decision.triggers)
        continue
    optimizer.step()
print(f"Final weight: {model.weight.item():.4f}")  # 1.9330
```

在支持 `get_total_norm` 的 PyTorch 中运行。使用混合精度时先还原梯度缩放，累积梯度时仅在真正的更新边界检查。跳过更新时也要处理按更新计步的调度器。只有更新后回调的框架无法靠这个回调阻止已发生的更新。

</details>

## 哪些场景值得接入

- **多张卡各自决定跳步，模型参数开始分叉。** 所有进程按相同顺序调用 `DistributedPreCommitBarrier.evaluate_synchronized`，共同执行或跳过更新。在双卡 DDP 注入实验中，决策分歧从 3/3 降至 0/3。
- **每换一个框架就重写训练控制逻辑。** 用 [Bridge](docs/integration-guide.md) 暴露观察值，复用策略。只向具备相应能力的适配器授权写回。
- **担心 Agent 随意修改学习率。** 用 `InterventionPolicy` 明确范围、次数和冷却时间，绑定优化器。通过 MCP 提交提案，保留决策记录。
- **需要判断新阈值会误拦多少正常步骤。** 对已有 flight log 执行 `wetrain-control replay`，先比较决策。回放不预测替代策略下的最终模型质量。

<details>
<summary>多进程更新、MCP 配置与离线回放示例</summary>

```python
from wetrain.governance import DistributedPreCommitBarrier, TorchDistributedBackend

# After process group initialization, wrap the gate above on every rank.
barrier = DistributedPreCommitBarrier(gate, backend=TorchDistributedBackend())
# Inside the loop, replace the local gate.evaluate call with this collective.
decision = barrier.evaluate_synchronized(
    step=step, local_metrics={"grad_norm": norm.item(), "loss": loss.item()}
)
```

在已安装 WeTrain 的 Python 环境中配置 MCP 客户端。

```json
{
  "mcpServers": {
    "wetrain": {
      "command": "python",
      "args": ["-m", "wetrain.governance.control_cli", "mcp-serve"]
    }
  }
}
```

```bash
wetrain-control replay run.wtflight.jsonl --max-kl 0.10 --html-out report.html
wetrain-control ui --flight-log run.wtflight.jsonl
wetrain-control doctor --format markdown
```

</details>

## 当前状态

| 项目 | 状态 |
| --- | --- |
| 版本 | v0.1.1 |
| 运行环境 | Python >= 3.10 |
| License | MIT |
| 测试 | [持续集成](https://github.com/isLinXu/WeTrain/actions/workflows/ci.yml) |
| 当前最适合 | 本地实验、PyTorch/MLX 训练、RLVR/后训练监督、外部框架集成 |
| 尚未生产就绪 | 多机 NCCL 验证、DeepSpeed Stage 2/3 生产落地 |

- 验收清单：[docs/plans/agent-driven-training-acceptance.md](docs/plans/agent-driven-training-acceptance.md)
- CI 覆盖与支持边界：[docs/integration-support-matrix.md](docs/integration-support-matrix.md)
- 公共 API 与兼容 shim 策略：[docs/public-api-surface.md](docs/public-api-surface.md)

## 论文与实验数据

**[WeTrain: Decoupling an Agent-Native Training Control Plane from Heterogeneous Execution Engines](https://arxiv.org/abs/2612.45090)**

Xu Lin · [arXiv:2612.45090](https://arxiv.org/abs/2612.45090) · [PDF](https://arxiv.org/pdf/2612.45090) · [Hugging Face Papers](https://huggingface.co/papers/2612.45090)

[存档 PDF](https://github.com/isLinXu/WeTrain/releases/download/v0.1.0/main.pdf) · [实验快照与中文复现指南](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/README.zh-CN.md) · [双卡实验记录](docs/experiments/WeTrain_TRL_NCCL_AND_AGENT_OUTER_LOOP_2026-12-26.md)

论文实验保存在 v0.1.0 的固定快照中。要核对论文数字，请在独立目录使用该版本。上面的六个 CPU 演示只需安装当前版本。

双卡故障注入实验中，最大参数差从 4.61×10⁻⁵ 降为零。无故障的 FSDP2 对照实验中，平均准确率低了 2.60 个百分点。进程保持一致和模型精度提升是两个需要分别验证的问题。

## 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install wetrain
```

开发时可在仓库根目录执行 `python -m pip install -e .`。若未以 editable 模式安装，运行测试或示例时需设置 `PYTHONPATH=src`。

<details>
<summary>可选依赖与验证命令</summary>

```bash
pip install -e ".[dev]"                  # 开发与 CI 工具
pip install -e ".[huggingface]"          # 可选 Transformers/Accelerate 依赖
pip install -e ".[server]"               # 可选 REST/WebSocket 服务（已包含于 .[dev]）
```

常用验证门控：

```bash
python scripts/validate_dev.py            # 快速门控：单元测试 + lint + mypy + 文档
python scripts/validate_dev.py --foreign  # 额外检查外部训练端集成
python scripts/validate_dev.py --full     # 发布前全量 pytest + 外部训练端验证
python scripts/sync_docs.py --check       # 检查 README 版本、测试数与支持子集表是否同步
```

</details>

REST 服务鉴权（`WETRAIN_API_KEY`）与部署说明见 [docs/server-deployment.md](docs/server-deployment.md)。TRL、LLaMA-Factory、Unsloth、MS-Swift 等外部框架需按各自兼容矩阵单独安装依赖。

## 接入模式

### 1. 外部框架 Bridge（推荐）

由外部框架持有训练循环，每步调用 `observe_step`：

<details>
<summary>展开 Bridge 接入示例</summary>

```python
from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy

bridge = (
    Experiment("external-loop")
    .model("external_model", weight=0.0)
    .optimizer("sgd", learning_rate=0.08)
    .goal(primary_metric="loss", direction="min", target=0.01, max_steps=100)
    .interventions(
        InterventionPolicy.learning_rate(
            max_calls=8,
            cooldown_steps=3,
            min_lr=1e-5,
            max_lr=0.2,
        )
    )
    .agent(AdaptiveLRAgent())
    .bridge()
)

for step in range(1, bridge.goal.max_steps + 1):
    lr = bridge.graph.get("optimizer").config["learning_rate"]
    loss = framework_train_step(learning_rate=lr)
    result = bridge.observe_step(
        step=step,
        metrics={"loss": loss},
        optimization={"learning_rate": lr},
    )
    if result.should_stop:
        break

final = bridge.finish()
```

</details>

<details>
<summary>托管循环与强化学习适配器</summary>

### 2. Python-First Runtime

```python
from wetrain import AdaptiveLRAgent, Experiment

result = (
    Experiment("linear-regression")
    .model("linear_model", weight=0.0, bias=0.0)
    .optimizer("sgd", learning_rate=0.08)
    .goal(primary_metric="loss", direction="min", target=0.002, max_steps=80)
    .agent(AdaptiveLRAgent())
    .runtime(training_step)
    .run()
)
```

### 3. Managed PyTorch

```python
from wetrain import AdaptiveLRAgent, TorchExperiment

result = (
    TorchExperiment("torch-run")
    .torch(model=model, optimizer=optimizer, dataloader=dataloader, loss_fn=loss_fn)
    .goal(primary_metric="loss", direction="min", target=0.02, max_steps=60)
    .agent(AdaptiveLRAgent())
    .run()
)
```

### RL / 后训练薄适配器示例

```python
from wetrain import Experiment, InterventionPolicy, KLDivergenceGuard
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import (
    build_pytrio_adapter, build_verl_adapter, build_trl_callback,
)

exp = (
    Experiment("rl-run")
    .interventions(InterventionPolicy.learning_rate(min_lr=1e-6, max_lr=2e-4))
    .agent(KLDivergenceGuard(max_kl=0.10, metric="kl"))
)

# PyTRIO（远程 RL API + PreCommitGate）
adapter = build_pytrio_adapter(
    exp.bridge(), learning_rate=5e-5,
    pre_commit_gate=PreCommitGate(PreCommitGatePolicy(max_kl=0.10)),
)
# verl: build_verl_adapter(exp.bridge(), optimizer=actor_optimizer)
# trl:  callbacks=[build_trl_callback(exp.bridge())]
```

全部框架接入方式（`pytrio`、`twinkle`、`verl`、`trl`、`openrlhf`、`torchtune`、`megatron`、`torchtitan`、`deepspeed`、`mlx_lm`、`diffusers`、`lerobot`、`areal`、`axolotl`、`accelerate`、`ray_train`、`slime`、`tunix`、`optax`、`keras`、`lightning`、`yolo`、`llamafactory`、`unsloth`、`ms_swift`）见 [docs/integration-guide.md](docs/integration-guide.md)。

</details>

## 安全治理与 Readiness 门禁

所有内置训练写操作都必须在 `InterventionPolicy` 中显式授权；空策略不授权任何写入。Agent 发起 checkpoint 恢复需通过 `.with_restore_checkpoint(...)` 显式开启。自动回滚默认启用 `magnitude_guard_factor=10.0`，防止窗口通过后的数量级发散（传 `None` 恢复旧清除行为，传 `persist_watch=True` 全程监控）。

<details>
<summary>CI 与上线前检查</summary>

Sandbox 预览（`experiment.run_sandbox(...)`）使用独立状态副本，不调用 `apply`。CI 与上线前可执行：

```bash
wetrain readiness artifact --root artifacts --run generic-bridge-demo --json
wetrain readiness soak --root artifacts --name wetrain-soak --steps 1000 --json
wetrain readiness batch --root artifacts --name wetrain-validation --json
wetrain readiness workload --factory soak_factory.py:build --steps 1000 --json
```

退出码 `0` 表示无 readiness error；`2` 表示存在阻塞问题。

</details>

## 控制平面 CLI 与常用命令

<details>
<summary>展开 CLI 命令</summary>

```bash
# 控制平面认证、What-If 重放、环境诊断、MCP 服务与实时看板
wetrain-control doctor --format markdown
python -m wetrain.governance.control_cli certify --adapter all
python -m wetrain.governance.control_cli replay run.wtflight.jsonl \
    --max-kl 0.10 --html-out report.html
python -m wetrain.governance.control_cli mcp-serve
python -m wetrain.governance.control_cli ui --flight-log run.wtflight.jsonl

# 核心 CLI（产物、看板、记忆、spec、自动研究）
wetrain artifacts list --root artifacts
wetrain dashboard compare --root artifacts --json
wetrain memory search loss \
    --store artifacts/linear-regression-mvp/memory-store.sqlite --json
wetrain research run --factory examples/auto_research_demo.py:build \
    --root artifacts --name auto-research-demo --json
wetrain spec run artifacts/some-experiment/execution_spec.json --json
```

`LLMAdvisorAgent`（Ollama 原生 `/api/chat` 与 OpenAI-compatible 端点）、`AutoResearchLoop`、`confirm_candidate`、`FrozenLRAgent`、`StageMachineAgent`、`SharedAgentBus`、生命周期回调与 `TorchAutoTrainConfig` 的详细说明见 [docs/API_REFERENCE.md](docs/API_REFERENCE.md) 与 [docs/TUTORIAL.md](docs/TUTORIAL.md)。

</details>

## 快速示例

<details>
<summary>按框架查看示例</summary>

```bash
PYTHONPATH=src python3 examples/linear_regression_mvp.py
PYTHONPATH=src python3 examples/torch_linear_regression.py
PYTHONPATH=src python3 examples/generic_bridge_demo.py
PYTHONPATH=src python3 examples/foreign_adapter_demo.py
PYTHONPATH=src python3 examples/rl_control_plane_frameworks_demo.py
PYTHONPATH=src python3 examples/mlx_lm_wetrain_demo.py
```

更多示例见 `examples/`（含 `pytrio_grpo/`、`pytrio_dpo/`、`pytrio_retool/`、`pytrio_rl_advanced/`、`optax_wetrain_demo.py`、`keras_wetrain_demo.py`、`hf_trainer_wetrain_demo.py`、`yolo_wetrain_demo.py`）与批量验证脚本 `scripts/verify_rl_and_distributed_adapters.py`。

</details>

## PyTorch 支持范围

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

## 当前限制

- **分布式**：CPU/Gloo 多进程 DDP（`run_distributed` / `env://`）已覆盖；有 >= 2 张 GPU 时自动运行多卡 NCCL smoke。多机 NCCL 与 DeepSpeed Stage 2/3 尚未经过生产级验证。
- **Checkpoint 与 ZeRO**：FSDP / DeepSpeed ZeRO wrap 及权重 sidecar 的 full `state_dict` gather 已接通；ZeRO stage >= 2 的 optimizer state 暂不写入 sidecar。
- **LoRA**：Runtime LoRA 当前仅面向 `nn.Linear` 模块。
- **Agent 与 Critic**：多数内置 Agent 为阈值或平台期策略（多阶段 LR 可用 `StageMachineAgent`）。在线 RLVR Critic 门控在缺乏有效类分离度时默认安全钳位至 `alpha=0`。
- **LLM Advisor**：本地模型可能增加单步耗时，建议使用紧凑 JSON、小 token 预算或异步/低频调用。
- **Readiness**：Readiness 检查是工程护栏，不等价于形式化安全证明。

## 文档与 Agent 入口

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

## 项目结构

<details>
<summary>查看目录</summary>

```text
src/wetrain/          核心库（领域子包 + 冻结兼容 shim）
examples/             可运行示例（托管、Bridge、RLVR、外部框架）
tests/                单元测试、属性测试与集成测试
docs/                 指南、API 参考、实验报告与归档
scripts/              开发门控、文档同步与验证脚本
artifacts/            本地产物输出（gitignored）
```

</details>

## Roadmap

1. 多机 NCCL 与生产级 DeepSpeed Stage 2/3 验证。
2. ~~多阶段状态机 Agent~~（`StageMachineAgent` / `PolicyPhase`）。
3. ~~Agent 间只读共享协议~~（`SharedAgentBus` / `AgentSnapshot`）。
4. ~~存储后端（`S3`/`GCS` 经 `wetrain[storage]`）~~。
5. 可插拔 per-sample loss 策略与经校准的 Critic value head。
6. 实时 HTTP/SSE 控制平面看板增强。
