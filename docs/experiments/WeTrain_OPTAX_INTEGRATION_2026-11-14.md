# JAX / Optax 原生训练接入与验证

基线 `369a600`；实现提交 `5d31659`。本批将后端能力契约推进到真实非 PyTorch 训练：新增薄 `OptaxLoopAdapter`，复用 foreign 的能力检查、干预治理、LR 读回验证与失败锁定。JAX/Optax 持有模型、JIT step、优化器状态和原生 checkpoint。

## 接入契约

- 调用方提供当前优化器状态的 getter/setter。每次原生更新后先发布新状态，再调用 `report_step`；下一步使用可能被替换的状态。Agent 经 MutationProvider 修改控制面，adapter 只替换原生 LR 条目。
- 使用外层 `optax.inject_hyperparams` 的非 schedule LR；保留计数器、动量、其他超参数及 schedule 状态，保留 LR dtype 和设备位置。拒绝低精度、向量/复制、多设备和不可访问的 LR 状态。
- 根据 [Optax 官方契约](https://optax.readthedocs.io/en/latest/api/generated/optax.schedules.inject_hyperparams.html)，schedule 管理的超参数会在 update 中重算，手工覆盖不生效。因此接入显式拒绝由 schedule 管理的 LR，其他超参数的 schedule 可继续使用。
- 原生写入读回不匹配时，停止控制路径、阻止 checkpoint 发布，并要求框架恢复后重建 adapter。状态恢复的最终来源仍是调用方的原生 checkpoint。
- 当前限单进程、单设备 LR；拒绝 JAX multi-host 和误开启 Torch distributed 同步。对多机的拒绝测试通过模拟 process count 完成，不是实际多机训练验证。
- 导入公开 API 不加载 JAX、Optax 或 Torch；新增 `jax` 安装 extra 和独立可选 CI job，核心依赖不增加训练框架。

## 验证设计

新增 24 项回归（15 项无 JAX 依赖的结构/边界测试、9 项可选 JAX 集成测试），完整套件收集数 1232。

真实 CPU/JIT 验证包含：

1. 动量 SGD 和 AdamW：无 Agent 的 Bridge 接入与未包装的原生循环，最终参数和完整优化器状态逐项精确相等。
2. Agent 在第 1 步后将 LR 从 0.1 调为 0.05；接下来各步与手工调整 LR 的原生参考实现，参数和完整优化器状态逐步精确相等。验证不依赖“graph 中的 LR 改了”这一间接信号。
3. 同样的 Agent 在预算为零时不改变原生训练轨迹；实际执行计数为零。
4. 调用方尊重 `should_stop`，在第 2 步停止。演示中的 `plateau_probe` 是单独命名的合成停止探针，`loss` 来自真实线性回归。
5. LR 调整后，由原生调用方保存参数和优化器状态，再恢复并继续更新，与不中断的原生轨迹一致。此测试不代表 Agent 历史、预算和原生状态的联合恢复已经实现。
6. schedule LR 被拒绝；其他超参数的 schedule 保留。无效 setter、过期状态、不可写/不兼容结构均有针对性拒绝或失败验证。

主验证环境为 Python 3.12.14、JAX/JAXlib 0.11.2、Optax 0.2.8，CPU。完整开发门控通过：Ruff、mypy（151 个源码单元）、pytest **1223 passed / 9 skipped / 3 subtests passed**、文档同步、foreign **14 passed / 0 failed / 9 skipped**。Python 3.10 无 JAX 环境为 **15 passed / 9 skipped**，最低版本依赖环境的 mypy 也通过。

另在全新 venv 中安装 WeTrain wheel、JAX/Optax 与 pytest，确认不存在 Torch。取消源码路径后，两种真实演示仍通过，`pip check` 通过；该环境的专项测试为 **24 passed**。因此此接入不依赖已有 Torch 安装。

六步演示的实际最终 loss 如下（固定输入及初值，无收益保证）：

| 原生 optimizer | 原生 | 只观察 | Agent 首步后减半 LR |
| --- | ---: | ---: | ---: |
| SGD + momentum | 0.632651 | 0.632651 | 0.401220 |
| AdamW | 0.156305 | 0.156305 | 0.566764 |

同一干预在这两个示例中的收益方向不同；本批验收的是原生语义保持、治理和干预真实生效，不是策略普适改进。

详细命令和原始日志见验证证据（历史记录未附）。

## 范围与持续缺口

这些结果证明当前控制契约接入了另一种真实训练后端，不能证明所有模型/任务覆盖、策略普遍提高精度，或 GPU、多机、多个 optimizer 的自动协调已完成。实际执行方仍必须将 getter/setter 暴露的状态传入下一步；读回本身不能证明任意用户循环正确消费了该状态。

原有审计待办仍为 **20 项（3 P1、17 P2）**；本批新增后端接入，不自动关闭原有 Managed loss、恢复、研究排序等问题。持续目标及未完成验收项见[目标清单](../plans/agent-driven-training-acceptance.md)。
