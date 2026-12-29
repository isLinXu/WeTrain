> **文档状态：早期产品愿景与设计草案，不是当前功能清单或 Agent 权限契约。**
> 本文中的未来式目标、技术建议和示例不应当作已实现能力。当前边界以
> [AGENTS.md](../AGENTS.md)、[README](../README.zh-CN.md)、
> [外部框架接入指南](integration-guide.md) 和实际 capability/binding 契约为准。
> 特别是，Agent 不能直接任意修改 Graph；运行时写入必须经过受治理的
> `MutationProvider`，foreign trainer 写回还需要显式的原生消费契约。

当前主流训练框架（PyTorch Lightning、MMEngine、Accelerate、DeepSpeed、Megatron、Ultralytics YOLO、Composer 等）本质上仍然是：

> “以人类脚本编排”为中心的 training runtime。

但未来的训练系统，会逐渐演化为：

> “以 Agent 调度 + 可观察训练状态 + 自适应策略”为中心的 autonomous training operating system。

你提到的 **WeTrain**，如果从第一性原理重新设计，其实不应该只是一个“Trainer 封装库”，而应该是：

# WeTrain = Agent-native Training OS

核心目标不是：

- 帮用户少写 train.py

而是：

- 让训练系统具备：
  - 自解释
  - 自调度
  - 自恢复
  - 自优化
  - 多Agent协作
  - 人类监督
  - 可组合知识流
  - 长周期实验记忆

这会比传统框架高一个时代。

------

# 一、未来训练框架会发生什么变化

目前训练系统的问题：

| 当前范式            | 本质问题           |
| ------------------- | ------------------ |
| train.py 驱动       | 不可观测           |
| callback 地狱       | 状态割裂           |
| shell+yaml 配置     | 缺乏语义           |
| wandb logging       | 只是记录，不会行动 |
| 超参搜索            | 无长期记忆         |
| 多GPU orchestration | 仍是静态图         |
| trainer abstraction | 无法表达“目标”     |

未来一定会变成：

| 下一代范式                   | 特征           |
| ---------------------------- | -------------- |
| Goal-driven Training         | 目标驱动       |
| Agent Supervisor             | Agent监管训练  |
| Runtime Graph OS             | 训练图操作系统 |
| Self-healing Training        | 自恢复         |
| Dynamic Curriculum           | 动态课程学习   |
| Autonomous PEFT              | 自动微调       |
| Continuous Experiment Memory | 长期实验记忆   |
| Human-in-the-loop            | 人类协同监督   |

而你现在做 WeTrain，正好可以直接跳过传统阶段。

------

# 二、WeTrain 应该如何定义

我建议：

# 不要定义成 Trainer

而定义成：

# “训练时智能操作系统（Training Runtime OS）”

------

# 三、WeTrain 的核心架构（未来版本）

我建议采用：

# 六层架构

------

# Layer 1：Execution Runtime（执行层）

负责：

- PyTorch runtime
- CUDA
- DDP/FSDP
- AMP
- checkpoint
- graph compile
- distributed engine

类似：

- torch
- deepspeed
- accelerate

但：

> 这一层应该是“可热插拔 runtime backend”

例如：

```
runtime = WeTrainRuntime(
    backend="fsdp"
)
```

未来：

- NCCL
- UCC
- XLA
- Triton runtime
- Vulkan
- Apple Metal

都可以挂接。

------

# Layer 2：Component Graph（组件图）

核心创新之一。

传统：

```
model
optimizer
scheduler
dataloader
loss
```

WeTrain 应该：

# 一切皆节点（Everything is Node）

例如：

```
graph = (
    DatasetNode()
    >> AugmentNode()
    >> ModelNode()
    >> LossNode()
    >> EvalNode()
)
```

然后：

# 受治理的组件变更（当前实现边界）

当前 `Graph` 记录训练组件、配置和依赖关系。Agent observe/decide 时拿到隔离视图；apply 时拿到 clone 后的 graph 和窄接口 `MutationProvider`。
只有 WeTrain 明确实现、后端声明支持且治理策略允许的动作，才能通过对应 mutation 方法生效。foreign trainer 还要求把值写到框架实际读取的位置，并尊重该框架的消费时点。

因此，下列内容是需要逐项设计、绑定和验证的**候选能力**，不是“Agent 可以直接操作 graph”的现有权限：

- 替换 optimizer
- 注入 LoRA
- 修改 attention
- 动态冻结层
- 动态 curriculum
- 自动 pruning（当前没有通用原生写回契约）

实现和验证状态按[集成验证与支持边界](integration-support-matrix.md)逐项查看。添加新动作前应补齐 mutation、capability、治理、checkpoint/recovery 和 native-consumer 证据。

------

# Layer 3：State Space（训练状态空间）

这是最重要的。

传统框架：

```
loss.item()
```

未来需要：

# 训练状态向量化

例如：

```
state = {
    "loss_curve": ...,
    "grad_entropy": ...,
    "activation_sparsity": ...,
    "attention_drift": ...,
    "gpu_fragmentation": ...,
    "lr_phase": ...,
    "optimizer_energy": ...,
}
```

然后：

# Agent 读取 state 并决策。

这是未来训练系统的核心。

否则 Agent 无法真正理解训练。

------

# Layer 4：Agent Supervisor（智能监督层）

这是 WeTrain 的灵魂。

例如：

```
agent.observe(state)
agent.decide()
agent.act(graph)
```

Agent 能：

- 自动调学习率
- 自动 early stop
- 自动切换 augmentation
- 自动 curriculum
- 自动 sample mining
- 自动 PEFT
- 自动 debug NAN
- 自动恢复 checkpoint
- 自动资源调度

甚至：

# 自动论文实验

例如：

```
Goal:
maximize mAP under 8M params
```

Agent 自动：

- 搜索结构
- 修改neck
- 调参
- 训练
- 对比
- 汇总

这会非常强。

------

# Layer 5：Experiment Memory（长期记忆）

这一层目前几乎没人做对。

未来训练系统需要：

# “实验记忆图谱”

而不是：

```
runs/
```

例如：

```
memory.query(
    "best lr for yolov12 attention models"
)
```

Agent 可以：

- 学习历史实验
- 学习失败经验
- 学习数据分布
- 学习不同GPU表现

这会形成：

# Training Foundation Memory

长期价值极高。

------

# Layer 6：Human-Agent Collaboration

这里会决定未来体验。

例如：

```
@research_agent
try:
    replace c2f with light4aattn
```

Agent：

- 自动修改 graph
- 自动生成实验
- 自动训练
- 自动评估
- 自动汇报

人类：

- 审批
- 干预
- 指定目标

最终形成：

# AI Research Copilot

------

# 四、WeTrain 不应该只是“训练”

而应该支持：

| 模块     | 未来方向      |
| -------- | ------------- |
| Train    | 训练          |
| Eval     | 自动评估      |
| Search   | NAS/策略搜索  |
| Compress | 量化剪枝      |
| PEFT     | LoRA/Adapter  |
| Distill  | 蒸馏          |
| Deploy   | TensorRT/ONNX |
| Observe  | 可观测性      |
| Explain  | 训练解释      |
| Agent    | 智能体调度    |
| Memory   | 实验记忆      |

最终：

# WeTrain = AI Research Infrastructure

------

# 五、你应该重点做的创新（真正有壁垒）

我认为真正有壁垒的不是：

- Trainer API

而是：

------

## 1. Training State Representation

即：

# 如何表示“训练状态”

这是未来 Agent 训练的核心。

------

## 2. Runtime Graph Mutation

即：

# Agent 如何动态修改训练图

这个极少有人做。

------

## 3. Experiment Memory

长期实验知识。

这个价值会越来越大。

------

## 4. Human-Agent Protocol

人类如何管理多个训练Agent。

这会变成：

# AI实验室OS

------

# 六、建议技术栈

我建议：

| 层        | 技术                 |
| --------- | -------------------- |
| Runtime   | PyTorch 2.x          |
| Graph     | torch.fx + custom IR |
| Config    | Python-first         |
| Agent     | MCP + tool graph     |
| Backend   | FSDP/DeepSpeed       |
| Observe   | OpenTelemetry        |
| Queue     | Ray/Celery           |
| Memory    | Neo4j + Vector DB    |
| UI        | React + DagGraph     |
| Event Bus | Kafka/Redis Streams  |

------

# 七、真正重要的一点

你不要做：

# “另一个Trainer框架”

而要做：

# “面向Agent时代的训练操作系统”

这是本质区别。

未来：

- Trainer 会消失
- train.py 会消失
- yaml 会消失

取而代之的是：

```
goal = """
maximize AP50
under 4M params
real-time edge deployment
"""

agent.run(goal)
```

而 WeTrain：

就是这个系统的 runtime substrate。
