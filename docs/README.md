# WeTrain 文档导航

本目录集中维护 WeTrain 的核心文档。[论文复现指南](https://github.com/isLinXu/WeTrain/blob/v0.1.0/arxiv_repro/README.zh-CN.md)列出公开数据与验证步骤。

## 核心入口

| 文档 | 说明 |
| --- | --- |
| [TUTORIAL.md](TUTORIAL.md) | 入门教程：Python-first、Managed PyTorch 与 Bridge 模式上手 |
| [API_REFERENCE.md](API_REFERENCE.md) | 公开 API、Agent 协议、治理策略、Research Loop 与 CLI 完整参考 |
| [integration-guide.md](integration-guide.md) | 外部框架接入指南（HF Trainer / Lightning / Keras 3 / JAX-Optax / YOLO / TRL / Unsloth / MS-Swift） |
| [integration-support-matrix.md](integration-support-matrix.md) | 各框架与分布式路径的 CI 证据等级与支持边界 |
| [server-deployment.md](server-deployment.md) | FastAPI 控制平面服务部署、鉴权与进程守护说明 |
| [wandb-swanlab-integration-guide.md](wandb-swanlab-integration-guide.md) | W&B / SwanLab / TensorBoard 观测追踪接入指南 |

## 架构、演进与验收

| 文档 | 说明 |
| --- | --- |
| [WeTrain = Agent-native Training OS.md](WeTrain%20=%20Agent-native%20Training%20OS.md) | 早期产品愿景与六层设计草案（非当前权限契约） |
| [plans/agent-driven-training-acceptance.md](plans/agent-driven-training-acceptance.md) | 跨模型、跨后端通用训练控制平面的验收标准与进展 |
| [module-consolidation-plan.md](module-consolidation-plan.md) | `src/wetrain/` 根目录模块渐进式分组收敛规划 |
| [public-api-surface.md](public-api-surface.md) | 顶层 API、领域子包与 flat-module 兼容 shim 的稳定性和退役策略 |

## 实验记录与论文数据

| 目录 | 内容 |
| --- | --- |
| `experiments/` | 实证与对照实验报告（含 [A100 单机/多机 DDP/FSDP 实证](experiments/WeTrain_A100_DDP_FSDP_RECOVERY_2026-12-01.md)、[PyTRIO 8 类 RL/偏好优化实证](experiments/WeTrain_PyTRIO_RL_POSTTRAINING_2026-12-04.md) 及 CIFAR/VLM/策略迁移/消融报告等） |
| [论文数据](https://github.com/isLinXu/WeTrain/tree/v0.1.0/arxiv_repro/archive/) | 论文实验的脱敏记录、统计结果和复跑数据 |
