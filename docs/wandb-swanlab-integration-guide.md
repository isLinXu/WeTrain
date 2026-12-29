# WeTrain × WandB × SwanLab 集成指南

> 版本: v0.5.0 | 适用: wetrain ≥ 0.5.0

---

## 1. 概述

WeTrain 已原生集成 **Weights & Biases (wandb)** 与 **SwanLab** 两个 AI 训练可视化平台，支持通过统一的 `TrackerHub` 接口将训练指标、超参数、图像、直方图等数据同步到多个平台，实现训练过程的跨平台观测与对比分析。

### 1.1 功能特性

| 能力 | WandB | SwanLab | TensorBoard |
|------|:-----:|:-------:|:-----------:|
| 标量指标 (loss/acc/lr) | ✅ | ✅ | ✅ |
| 图像日志 | ✅ | ✅ | ✅ |
| 直方图 (梯度/权重分布) | ✅ | ⚠️ 降级为列表 | ✅ |
| 表格数据 | ✅ | ⚠️ 降级为文本 | ⚠️ 降级为 Markdown |
| 超参数配置记录 | ✅ | ✅ | ⚠️ best-effort |
| 模型权重自动上传 | ✅ (`wandb.watch`) | ❌ | ❌ |
| 离线模式 | ✅ | ✅ (`mode="disabled"`) | ✅ |
| 团队协作 | ✅ | ✅ | ❌ |
| 自托管 | ✅ (Local) | ✅ (社区版) | ✅ |

### 1.2 架构设计

```
┌─────────────────────────────────────────────────────────────┐
│                    WeTrain Training Loop                     │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │  Experiment  │  │   Runtime   │  │   TrainingLoop      │  │
│  │  .track()    │──│  .run()     │──│  fire_callbacks()   │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
│                                              │              │
│                              ┌───────────────┘              │
│                              ▼                              │
│                    ┌──────────────────┐                     │
│                    │  TrackingCallback │                     │
│                    │  (生命周期钩子)    │                     │
│                    └──────────────────┘                     │
│                              │                              │
│                    ┌─────────┴─────────┐                    │
│                    ▼                   ▼                    │
│           ┌─────────────┐    ┌─────────────┐               │
│           │  TrackerHub  │    │  TrackerHub  │               │
│           │  (WandB)     │    │  (SwanLab)   │               │
│           └─────────────┘    └─────────────┘               │
│                   │                   │                      │
│           ┌───────┘                   └───────┐              │
│           ▼                                   ▼              │
│    ┌─────────────┐                   ┌─────────────┐        │
│    │  WandB Cloud │                   │ SwanLab Cloud│        │
│    │  / Local     │                   │  / Local     │        │
│    └─────────────┘                   └─────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. 环境准备

### 2.1 安装依赖

```bash
# 基础 wetrain（已包含 tracking 模块）
pip install -e .

# WandB
pip install wandb

# SwanLab
pip install swanlab

# TensorBoard（可选）
pip install tensorboard
```

### 2.2 验证安装

```python
from wetrain import Experiment, TrackingCallback
from wetrain.ops.tracking import (
    TrackerHub, WandBTracker, SwanLabTracker, TensorBoardTracker
)

print("✓ 集成模块导入成功")
```

---

## 3. WandB 认证配置

### 3.1 方式一：命令行登录（推荐）

```bash
wandb login
# 按提示输入 API Key（从 https://wandb.ai/authorize 获取）
```

### 3.2 方式二：环境变量

```bash
export WANDB_API_KEY="your-api-key-here"
```

### 3.3 方式三：代码内配置

```python
import wandb
wandb.login(key="your-api-key-here")
```

### 3.4 离线模式

```python
# 无网络环境调试时使用
wandb_tracker = WandBTracker(project="my-project")
# 或设置环境变量
# export WANDB_MODE=offline
```

---

## 4. SwanLab 认证配置

### 4.1 方式一：命令行登录（推荐）

```bash
swanlab login
# 按提示输入 API Key（从 SwanLab 用户设置 > API Key 获取）
```

### 4.2 方式二：代码内配置

```python
import swanlab
swanlab.login(api_key="your-api-key-here")
```

### 4.3 方式三：环境变量

```bash
export SWANLAB_API_KEY="your-api-key-here"
```

### 4.4 离线模式

```python
# 纯本地记录，不上传云端
swanlab_tracker = SwanLabTracker(project="my-project", mode="disabled")

# 或记录到本地目录后手动同步
swanlab_tracker = SwanLabTracker(project="my-project", mode="local", logdir="./swanlog")
# 训练完成后执行: swanlab sync ./swanlog
```

---

## 5. 集成方式

WeTrain 提供 **三种集成方式**，按推荐程度排序：

| 方式 | 适用场景 | 复杂度 | 灵活度 |
|------|---------|--------|--------|
| `Experiment.track()` | 快速接入、标准训练 | ⭐ 低 | ⭐⭐ 中 |
| `TrackingCallback` | 自定义指标筛选、多 tracker 组合 | ⭐⭐ 中 | ⭐⭐⭐ 高 |
| `TrackerHub` 裸接口 | 完全自定义 logging 逻辑 | ⭐⭐⭐ 高 | ⭐⭐⭐⭐ 最高 |

### 5.1 方式一：Experiment.track()（推荐）

最简单的方式，一行代码启用多平台 tracking：

```python
from wetrain import Experiment

exp = (
    Experiment("resnet50-cifar10")
    .model("resnet50", depth=50, num_classes=10)
    .dataset("cifar10", batch_size=128, num_workers=4)
    .optimizer("adamw", lr=1e-3, weight_decay=0.01)
    .goal(max_steps=10000, primary_metric="val_accuracy", direction="max")
    .track(
        # WandB 配置
        wandb={
            "project": "cv-experiments",
            "entity": "my-team",
            "name": "resnet50-run1",
            "tags": ["baseline", "cifar10"],
        },
        # SwanLab 配置
        swanlab={
            "project": "cv-experiments",
            "experiment_name": "resnet50-run1",
            "description": "ResNet50 baseline on CIFAR-10",
            "mode": "cloud",  # cloud | local | disabled
        },
        # TensorBoard 配置（可选）
        tensorboard={"log_dir": "runs/resnet50-cifar10"},
        # 通用配置
        metrics=["loss", "accuracy", "val_loss", "val_accuracy"],
        interval=10,              # 每 10 步记录一次
        log_system_metrics=True,  # 自动记录 learning_rate 和 epoch
    )
    .runtime(my_step_fn)
)

result = exp.run()
```

#### .track() 参数详解

```python
def track(
    self,
    *,
    wandb: dict[str, Any] | bool = False,
    swanlab: dict[str, Any] | bool = False,
    tensorboard: dict[str, Any] | bool = False,
    metrics: list[str] | None = None,
    interval: int = 1,
    log_system_metrics: bool = True,
) -> "Experiment":
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `wandb` | `bool \| dict` | `True` = 默认配置；`dict` = 传给 `WandBTracker` 的参数字典 |
| `swanlab` | `bool \| dict` | `True` = 默认配置；`dict` = 传给 `SwanLabTracker` 的参数字典 |
| `tensorboard` | `bool \| dict` | `True` = 默认配置；`dict` = 传给 `TensorBoardTracker` 的参数字典 |
| `metrics` | `list[str] \| None` | 要跟踪的指标名列表；`None` = 跟踪所有出现在 `state.metrics` 中的指标 |
| `interval` | `int` | 每 N 步记录一次，默认 1（每步都记） |
| `log_system_metrics` | `bool` | 是否自动记录 `system/learning_rate` 和 `system/epoch` |

### 5.2 方式二：TrackingCallback（灵活控制）

当你需要更细粒度的控制时，手动组装 `TrackerHub` 和 `TrackingCallback`：

```python
from wetrain import Experiment, TrackingCallback
from wetrain.ops.tracking import TrackerHub, WandBTracker, SwanLabTracker

# 1. 创建 TrackerHub
hub = TrackerHub()

# 2. 添加 WandB tracker
wandb_tracker = WandBTracker(
    project="cv-experiments",
    entity="my-team",
    name="resnet50-run1",
    config={"model": "resnet50", "dataset": "cifar10"},  # 初始超参数
)
hub.add(wandb_tracker)

# 3. 添加 SwanLab tracker
swanlab_tracker = SwanLabTracker(
    project="cv-experiments",
    experiment_name="resnet50-run1",
    description="ResNet50 baseline on CIFAR-10",
    mode="cloud",
)
hub.add(swanlab_tracker)

# 4. 创建 TrackingCallback
tracking_cb = TrackingCallback(
    hub,
    metrics=["loss", "accuracy", "val_loss", "val_accuracy"],
    interval=10,
    log_on_epoch_end=True,    # epoch 结束时记录
    log_on_train_end=True,    # 训练结束时记录 summary
    log_system_metrics=True,  # 记录 lr 和 epoch
)

# 5. 注册到 Experiment
exp = (
    Experiment("resnet50-cifar10")
    .model("resnet50", depth=50)
    .dataset("cifar10", batch_size=128)
    .callbacks(tracking_cb)
    .runtime(my_step_fn)
)

result = exp.run()
```

#### TrackingCallback 生命周期

| 钩子 | 触发时机 | 记录内容 |
|------|---------|---------|
| `on_train_start` | 训练开始前 | 从 `Graph` 提取的超参数配置 → `log_config` |
| `on_step_end` | 每步结束后 | 按 `interval` 筛选的指标 + `system/learning_rate` + `system/epoch` |
| `on_epoch_end` | 每个 epoch 结束 | 指标（`epoch/` 命名空间）+ `system/epoch` |
| `on_train_end` | 训练结束 | `train/total_time` + `train/best_metric` |
| `on_error` | 训练出错 | `system/error = 1.0` + 关闭所有 tracker |

**容错设计**：所有 tracker 调用均包裹 `try/except`，异常仅打印 warning，**绝不中断训练**。

### 5.3 方式三：TrackerHub 裸接口（完全自定义）

当你需要在训练循环中手动控制 logging 时机和内容时：

```python
from wetrain import Experiment
from wetrain.ops.tracking import TrackerHub, WandBTracker, SwanLabTracker

hub = TrackerHub()
hub.add(WandBTracker(project="cv-experiments"))
hub.add(SwanLabTracker(project="cv-experiments"))

# 在 step_fn 中手动调用
def my_step_fn(ctx):
    # ... 训练逻辑 ...
    loss = compute_loss(...)
    acc = compute_accuracy(...)

    # 手动记录标量指标
    hub.log_scalars({"loss": loss, "accuracy": acc}, step=ctx.state.step)

    # 手动记录图像（如可视化 attention map）
    if ctx.state.step % 100 == 0:
        hub.log_image("attention_map", attention_viz, step=ctx.state.step)

    # 手动记录直方图（如梯度分布）
    if ctx.state.step % 500 == 0:
        grads = [p.grad.flatten().cpu().numpy() for p in model.parameters() if p.grad is not None]
        all_grads = np.concatenate(grads)
        hub.log_histogram("gradients", all_grads, step=ctx.state.step, num_bins=64)

    # 手动记录表格（如样本预测对比）
    if ctx.state.step % 1000 == 0:
        hub.log_table(
            "predictions",
            columns=["image_id", "true_label", "pred_label", "confidence"],
            data=[["img_001", "cat", "cat", 0.95], ["img_002", "dog", "dog", 0.87]],
            step=ctx.state.step,
        )

    return {"metrics": {"loss": loss, "accuracy": acc}}

exp = Experiment("my-exp").runtime(my_step_fn)
result = exp.run()

# 训练结束后手动关闭
hub.finish()
```

---


## 6. CLI 命令行集成

WeTrain 的所有核心训练命令均已支持通过 CLI flags 启用 WandB / SwanLab / TensorBoard tracking，无需修改代码即可在命令行中完成多平台监控配置。

### 6.1 支持的 CLI 命令

以下命令均接受统一的 tracking flags：

| 命令 | 用途 |
|------|------|
| `wetrain track run` | 直接运行 factory 函数并启用 tracking |
| `wetrain spec run` | 通过 TorchExecutionSpec JSON 运行并启用 tracking |
| `wetrain research run` | 运行 auto-research loop 并启用 tracking |
| `wetrain readiness workload` | 运行 readiness soak test 并启用 tracking |

### 6.2 Tracking Flags 列表

所有上述命令共享以下参数：

```
--wandb-project PROJECT       WandB 项目名称
--wandb-entity ENTITY         WandB 团队/实体名称
--wandb-name NAME             WandB run 名称
--wandb-offline               WandB 离线模式（无需 API key）
--swanlab-project PROJECT     SwanLab 项目名称
--swanlab-name NAME           SwanLab 实验名称
--swanlab-mode MODE           SwanLab 模式: cloud | local | disabled
--tensorboard-dir DIR         TensorBoard 日志目录
--track-interval N            每 N 步记录一次（默认 1）
--track-metrics METRICS       逗号分隔的指标名，如 loss,accuracy
--no-system-metrics           禁用自动记录 learning_rate / epoch
```

### 6.3 命令示例

#### 6.3.1 `wetrain track run`（最简方式）

```bash
wetrain track run \
  --factory my_experiments.factory:make_exp \
  --root artifacts \
  --name my-run \
  --steps 1000 \
  --wandb-project my-project \
  --wandb-entity my-team \
  --swanlab-project my-project \
  --swanlab-mode cloud \
  --tensorboard-dir runs/my-run \
  --track-interval 10 \
  --track-metrics loss,accuracy
```

#### 6.3.2 `wetrain spec run` 带 tracking

```bash
wetrain spec run specs/resnet50.json \
  --wandb-project cv-experiments \
  --wandb-name resnet50-run1 \
  --swanlab-project cv-experiments \
  --swanlab-mode cloud \
  --tensorboard-dir runs/resnet50 \
  --track-interval 50
```

#### 6.3.3 `wetrain research run` 带 tracking

```bash
wetrain research run \
  --factory research.auto_research:build_loop \
  --root artifacts \
  --name auto-search-v1 \
  --rounds 20 \
  --wandb-project research \
  --swanlab-project research \
  --swanlab-mode cloud \
  --track-interval 1
```

#### 6.3.4 `wetrain readiness workload` 带 tracking

```bash
wetrain readiness workload \
  --factory tests.factories:make_workload \
  --root artifacts \
  --name readiness-check \
  --steps 100 \
  --wandb-project readiness \
  --wandb-offline \
  --swanlab-mode disabled \
  --tensorboard-dir runs/readiness
```

### 6.4 JSON 输出模式

添加 `--json` 参数可获取结构化输出，便于 CI/CD 流水线解析：

```bash
wetrain track run \
  --factory my_experiments.factory:make_exp \
  --wandb-project my-project \
  --swanlab-project my-project \
  --json
```

输出示例：

```json
{
  "status": "max_steps_reached",
  "step": 1000,
  "primary_metric": "loss",
  "final_metric": 0.0234,
  "best_metric": 0.0211,
  "tracking": {
    "wandb": {
      "project": "my-project",
      "mode": "online"
    },
    "swanlab": {
      "project": "my-project",
      "mode": "cloud"
    },
    "interval": 1,
    "system_metrics": true
  }
}
```

### 6.5 工作原理

CLI tracking 的底层实现采用 **monkey-patch 注入**：

1. 解析 CLI 参数中的 tracking flags
2. 临时替换 `spec_runner.experiment_from_spec` 函数
3. 在实验对象创建后自动调用 `experiment.track(...)` 注入配置
4. 训练结束后恢复原函数，保证无副作用

对于 `wetrain track run`、`wetrain research run`、`wetrain readiness workload`，tracking 配置直接应用于工厂返回的 `Experiment` 对象；对于 `wetrain spec run`，通过 patch 在 spec 反序列化后注入。

### 6.6 与代码内 `Experiment.track()` 的关系

| 场景 | 推荐方式 |
|------|---------|
| 快速实验 / CI 流水线 | **CLI flags**（无需改代码） |
| 固定实验配置 | 代码内 `Experiment.track()` |
| 动态参数搜索 | CLI flags + `--json` 输出 |
| 多环境复用（dev/staging/prod） | CLI flags 覆盖代码默认值 |

**注意**：CLI tracking flags 与代码内 `.track()` 调用不会冲突。如果 Experiment 已在代码中调用 `.track()`，CLI flags 会在其后执行，**覆盖同名参数**（如 project、name 等）。

---

## 7. 多平台协同最佳实践

### 7.1 同时使用 WandB + SwanLab + TensorBoard

```python
from wetrain import Experiment

exp = (
    Experiment("multi-platform-demo")
    .track(
        wandb={"project": "production-models", "entity": "my-org"},
        swanlab={"project": "production-models", "mode": "cloud"},
        tensorboard={"log_dir": "runs/production"},
        metrics=["loss", "accuracy", "val_loss", "val_accuracy", "f1"],
        interval=10,
        log_system_metrics=True,
    )
    .runtime(my_step_fn)
)
```

**平台互不干扰原理**：
- 每个 tracker 独立初始化自己的后端连接
- `TrackerHub` 通过 `try/except` 隔离各 tracker 的异常
- 一个 tracker 失败不会影响其他 tracker 的正常记录

### 7.2 配置隔离策略

```python
# 场景：团队同时使用 WandB（主平台）和 SwanLab（备份/国内加速）
hub = TrackerHub()

# WandB：完整功能，启用模型 watch
wandb_t = WandBTracker(
    project="production",
    entity="my-org",
    config={"architecture": "transformer", "layers": 12},
)
hub.add(wandb_t)

# SwanLab：轻量备份，仅记录关键指标
swanlab_t = SwanLabTracker(
    project="production-backup",
    mode="cloud",
)
hub.add(swanlab_t)

# 训练结束后，WandB 自动上传模型 artifact
# SwanLab 保留完整训练曲线用于国内团队查看
```

### 7.3 命名空间约定

TrackingCallback 自动使用以下命名空间，便于跨平台对比：

| 命名空间 | 示例 | 说明 |
|----------|------|------|
| 原始指标名 | `loss`, `accuracy` | 用户定义的指标 |
| `system/` | `system/learning_rate`, `system/epoch` | 系统自动记录的运行时信息 |
| `epoch/` | `epoch/loss`, `epoch/accuracy` | epoch 结束时的聚合值 |
| `train/` | `train/total_time`, `train/best_metric` | 训练结束时的汇总统计 |

---

## 8. 高级用法

### 8.1 WandB 模型权重自动跟踪

```python
import wandb

# 在 step_fn 中手动 watch 模型
wandb.watch(model, log="all", log_freq=100)
# log="gradients"  仅跟踪梯度
# log="all"        跟踪梯度 + 参数直方图
# log_freq=100     每 100 步记录一次
```

### 8.2 图像日志（训练可视化）

```python
from wetrain.ops.tracking import TrackerHub
import numpy as np

hub = TrackerHub()
hub.add(WandBTracker(project="my-project"))

# 记录生成的图像
image_array = np.random.rand(256, 256, 3)  # HWC 格式
hub.log_image("generated", image_array, step=step, caption="Epoch 10")

# 记录模型 attention 可视化
hub.log_image("attention", attention_weights, step=step)
```

**各平台图像支持对比**：

| 平台 | 支持格式 | 注意事项 |
|------|---------|---------|
| WandB | PIL Image, numpy array, file path | 自动转换，支持 caption |
| SwanLab | numpy array, file path | 通过 `swanlab.Image` 包装 |
| TensorBoard | numpy array | 需为 HWC 格式，不支持 caption |

### 8.3 直方图日志（梯度/权重分布）

```python
import torch

# 收集所有梯度
gradients = []
for param in model.parameters():
    if param.grad is not None:
        gradients.extend(param.grad.detach().cpu().numpy().flatten())

hub.log_histogram("gradients", gradients, step=step, num_bins=64)
```

### 8.4 断点续训与恢复

```python
# SwanLab 支持断点续训
swanlab_tracker = SwanLabTracker(
    project="my-project",
    experiment_name="run-001",
    mode="cloud",
)

# 训练中断后，使用相同 experiment_name 继续记录
# SwanLab 会自动合并到同一个实验中
```

### 8.5 异步日志（非阻塞）

```python
# SwanLab v0.8.0+ 支持异步日志
import swanlab

swanlab.init(project="my-project")

# 异步记录，不阻塞训练循环
future = swanlab.async_log({"expensive_metric": compute_metric()}, step=step)
```

---

## 9. 场景化配置推荐

### 9.1 服务器集群训练（推荐 WandB + SwanLab 双平台）

```python
exp.track(
    wandb={
        "project": "cluster-training",
        "entity": "research-team",
        "name": f"exp-{os.environ.get('SLURM_JOB_ID', 'local')}",
        "tags": ["ddp", "a100"],
    },
    swanlab={
        "project": "cluster-training",
        "experiment_name": f"exp-{os.environ.get('SLURM_JOB_ID', 'local')}",
        "mode": "cloud",
    },
    interval=50,  # 分布式训练降低日志频率
    log_system_metrics=True,
)
```

### 9.2 本地快速迭代调试（推荐 TensorBoard + SwanLab disabled）

```python
exp.track(
    wandb=False,           # 不上传到云端
    swanlab={"mode": "disabled"},  # 完全禁用
    tensorboard={"log_dir": f"runs/debug/{int(time.time())}"},
    interval=1,
    log_system_metrics=False,  # 减少噪音
)
```

### 9.3 团队协作（WandB 为主，SwanLab 为备）

```python
exp.track(
    wandb={
        "project": "team-project",
        "entity": "my-org",
        "name": f"{os.getenv('USER')}-{datetime.now():%Y%m%d-%H%M%S}",
    },
    swanlab={
        "project": "team-project-backup",
        "experiment_name": f"{os.getenv('USER')}-{datetime.now():%Y%m%d-%H%M%S}",
        "mode": "cloud",
    },
    interval=10,
)
```

### 9.4 生产环境监控（低频率 + 关键指标）

```python
exp.track(
    wandb={
        "project": "production",
        "entity": "my-org",
        "name": "production-run",
    },
    swanlab=False,
    metrics=["val_loss", "val_accuracy", "inference_latency"],  # 仅关键指标
    interval=100,  # 低频率记录
    log_system_metrics=True,
)
```

---

## 10. 完整可运行示例

```python
#!/usr/bin/env python3
"""WandB × SwanLab 多平台 tracking 完整示例。"""

from __future__ import annotations

import os
import time

import numpy as np

from wetrain import Experiment


def dummy_step_fn(ctx):
    """模拟训练 step。"""
    step = ctx.state.step

    # 模拟训练指标
    loss = 1.0 / (1.0 + step * 0.001) + np.random.normal(0, 0.01)
    acc = min(0.5 + step * 0.0001, 0.95) + np.random.normal(0, 0.005)
    val_loss = loss + 0.05
    val_acc = acc - 0.03

    # 模拟学习率衰减
    lr = 0.001 * (0.95 ** (step // 100))

    return {
        "metrics": {
            "loss": float(loss),
            "accuracy": float(acc),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_acc),
        },
        "optimization": {"learning_rate": float(lr)},
    }


def main():
    exp = (
        Experiment("wandb-swanlab-demo")
        .model("mlp", hidden_dim=256, num_layers=3)
        .dataset("synthetic", batch_size=64)
        .optimizer("adam", lr=1e-3)
        .goal(max_steps=500, primary_metric="val_accuracy", direction="max")
        .track(
            wandb={
                "project": "wetrain-demos",
                "name": f"demo-run-{int(time.time())}",
                "tags": ["demo", "multi-platform"],
            },
            swanlab={
                "project": "wetrain-demos",
                "experiment_name": f"demo-run-{int(time.time())}",
                "description": "WandB + SwanLab 多平台 tracking 演示",
                "mode": "cloud",
            },
            tensorboard={"log_dir": f"runs/demo-{int(time.time())}"},
            metrics=["loss", "accuracy", "val_loss", "val_accuracy"],
            interval=10,
            log_system_metrics=True,
        )
        .runtime(dummy_step_fn)
    )

    print("=" * 60)
    print("开始训练（同时记录到 WandB + SwanLab + TensorBoard）")
    print("=" * 60)

    result = exp.run()

    print(f"\n训练完成: status={result.status}, steps={result.steps}")
    print(f"最佳指标: {result.best_metric}")

    # 查看生成的 artifact 目录
    print(f"\nArtifact 目录: {exp.artifact_dir / exp.name}")
    print(f"TensorBoard 日志: runs/demo-*/")


if __name__ == "__main__":
    main()
```

运行效果：
```
============================================================
开始训练（同时记录到 WandB + SwanLab + TensorBoard）
============================================================
[step 10] system/learning_rate=0.001 | loss=0.907... | accuracy=0.512...
[step 20] system/learning_rate=0.001 | loss=0.862... | accuracy=0.523...
...
训练完成: status=max_steps_reached, steps=500
最佳指标: 0.923...

Artifact 目录: artifacts/wandb-swanlab-demo
TensorBoard 日志: runs/demo-1720.../
```

训练结束后：
- **WandB**: 访问 `https://wandb.ai/<entity>/wetrain-demos/runs/<run-id>`
- **SwanLab**: 访问 SwanLab 控制台查看 `wetrain-demos` 项目
- **TensorBoard**: 运行 `tensorboard --logdir runs/` 本地查看

---

## 11. 常见问题

### Q1: 训练时提示 "wandb is not installed"

```bash
pip install wandb
wandb login
```

### Q2: 训练时提示 "swanlab is not installed"

```bash
pip install swanlab
swanlab login
```

### Q3: WandB 和 SwanLab 的 run name 如何保持一致？

```python
run_name = f"run-{int(time.time())}"

exp.track(
    wandb={"project": "my-project", "name": run_name},
    swanlab={"project": "my-project", "experiment_name": run_name},
)
```

### Q4: 如何关闭某个平台的上传？

```python
# 关闭 WandB
exp.track(wandb=False, swanlab={"project": "my-project"})

# 关闭 SwanLab
exp.track(wandb={"project": "my-project"}, swanlab=False)

# 关闭所有外部 tracking（仅保留 TensorBoard）
exp.track(wandb=False, swanlab=False, tensorboard=True)
```

### Q5: 训练中断后如何恢复 tracking？

- **WandB**: 每次 `wandb.init()` 生成新的 run ID，中断后重新开始会创建新 run
- **SwanLab**: 使用相同的 `experiment_name` 会自动合并到同一个实验

### Q6: Tracker 异常会中断训练吗？

**不会**。`TrackingCallback` 和 `TrackerHub` 中所有 tracker 调用均包裹 `try/except`，异常仅打印 warning 日志，训练循环不受影响。

### Q7: 如何自定义记录的指标列表？

```python
# 仅记录关键指标，减少噪音
exp.track(
    wandb={"project": "my-project"},
    metrics=["val_loss", "val_accuracy"],  # 仅这两个指标
    interval=50,
)

# 不指定 metrics = 跟踪 state.metrics 中的所有指标
exp.track(wandb={"project": "my-project"})
```

### Q8: 分布式训练 (DDP) 中如何配置？

```python
import torch.distributed as dist

rank = dist.get_rank() if dist.is_initialized() else 0

# 仅在 rank 0 上启用 tracking
if rank == 0:
    exp.track(
        wandb={"project": "ddp-training"},
        swanlab={"project": "ddp-training"},
        interval=50,
    )
```

---

## 12. 参考链接

- **WandB 文档**: https://docs.wandb.ai/
- **SwanLab 文档**: https://docs.swanlab.cn/
- **WeTrain Tracking 模块**: `src/wetrain/ops/tracking.py`
- **WeTrain Callback 系统**: `src/wetrain/callback.py`

---

*本文档基于 WeTrain v0.5.0 生成。如有更新，请关注 CHANGELOG。*
