# 集成验证与支持边界

## v0.1.4 主动保护

[四个真实 CPU 对照示例](../README.zh-CN.md#训练保护对照实验) 使用 Python 3.12 和 PyTorch 2.15.0，覆盖原生 AdamW、Transformers 4.51.3 / 5.25.1 Trainer、TRL 1.21.0 SFTTrainer 及 Lightning 2.6.6 的两种导入路径。`tests/integration/test_protect_*.py` 核对原生参数、动量、保留的更新次数和学习率。Lightning 还检查梯度累积。四组都在第 2 步注入 NaN。四个框架均另外验证了更新后损坏 AdamW 动量时的快照恢复。

`wetrain.protect` 面向单进程、全精度、即时执行的原生 SGD、Adam、AdamW。Lightning 仅支持单优化器自动优化。多进程、混合精度、编译后的训练步及自定义优化器不在这组验证范围。跳步不会回退框架计数或调度器。详见[接入限制](integration-guide.md#protect-native-training)。

## 只读接入

已安装框架时，可直接运行 `python -m pip install wetrain==0.1.4`。从空环境开始可参考[四个框架的安装和训练命令](../README.zh-CN.md#框架接入)。

[`wetrain.attach` 快速入门](integration-guide.md#observe-native-training) 的单进程 CPU 测试在 Python 3.12、PyTorch 2.15.0 上运行，覆盖 Transformers 4.51.3 / 5.25.1、TRL 1.20.0 / 1.21.0 的 SFTTrainer、Lightning 2.6.6 的两种导入路径。各版本分别验证。示例不下载模型，训练数据在本地生成。

`tests/integration/test_quickstart_*.py` 用同一初始化的原生训练作对照，检查权重、步数、日志与回调卸载。CI 中 PyTorch 走基础矩阵，Lightning 走 `lightning-cpu`，Hugging Face 和 TRL 走 `huggingface-cpu` 与 `trainer-quickstarts`。这些用例只验证观测路径，分布式同步和写回需要分别验证。

本文记录各集成在仓库 CI 中的验证方式，并区分真实框架训练、条件式探测和模拟示例。它描述的是**当前验证证据**，不构成任意框架版本或工作负载的兼容性保证。

## 证据等级

| 等级 | 含义 |
|---|---|
| **CI A** | CI 有专用 job，安装真实框架，在 CPU 上运行至少一条 native training/control 路径。 |
| **CI B** | 主要 CI job 的 CPU 测试矩阵包含真实训练或 native parity 场景，但没有该框架专属 job。 |
| **条件式** | 测试/探测依赖可选包、GPU 或外部环境；普通 CI 可能跳过，结果必须附带实际 skip/pass 状态解读。 |
| **模拟** | 示例使用框架风格的 callback 或 fake trainer，不代表真实框架训练语义已验证。 |

测试源文件中存在真实场景，只表示项目有这类测试。若 CI 环境没有依赖、设备或平台，`skipif` 会让场景跳过；发布说明应报告实际运行结果，而不能只引用文件名。

## 框架矩阵

| 框架 / 接入 | 仓库内证据 | CI 中的执行方式 | 当前可陈述的范围 | 尚未由该证据建立的能力 |
|---|---|---|---|---|
| **Generic Foreign / 原生 PyTorch loop** | `tests/integration/test_backend_contract_conformance.py`；`tests/integration/test_foreign_framework_e2e.py` | **CI B**：主测试 job 安装 CPU PyTorch 并运行完整非 benchmark suite；公共 conformance helper 比较 native baseline、observe-only、手工控制和 Agent 控制，覆盖更新、stop、恢复。 | 具备确定性小型 PyTorch 训练中的 LR 消费、协作式停止及 native checkpoint + WeTrain sidecar 对照。 | 任意 optimizer/scheduler、任意数据管线、GPU 性能、长时训练和多机生产可靠性。 |
| **Hugging Face Trainer / TRL callback** | `test_hf_trainer_control_plane.py`、`test_hf_trainer_distributed_control.py`、`test_hf_trainer_data_weight_binding.py`、`test_foreign_framework_e2e.py` | **CI A**：`huggingface-cpu` job 在 Python 3.12 CPU 环境运行选定的 HF 场景；主 suite 另有模拟与单测。 | 已覆盖小型 CPU Trainer 的训练/验证指标、受治理控制、部分 work-unit / data-weight 及 native checkpoint/stop 场景；需按 job 实际测试选择解释范围。 | 所有 Transformers/Accelerate/TRL 版本组合、所有 scheduler、GPU/NCCL、多机恢复及真实大模型 SFT 的普遍兼容。 |
| **PyTorch Lightning** | `tests/integration/test_lightning_control_e2e.py` | **CI A**：独立 `lightning-cpu` job 在 Python 3.12 CPU 跑该测试文件；文件中的 GPU 参数场景在 CPU job 不会变成 GPU 证据。 | 真实 Lightning CPU loop 的 native observation、LR parity、stop 和 checkpoint/sidecar 路径。 | GPU job 在常规 CI 中执行、任意 Lightning strategy、任意 scheduler 和多节点生产恢复。 |
| **Keras 3** | `tests/integration/test_keras_control_e2e.py`、`tests/unit/test_keras_adapter.py` | **CI A**：JAX、PyTorch、TensorFlow 三个 backend job；TensorFlow job 固定 `tensorflow-cpu==2.20.0`，其余依赖由 extras 约束解析。 | 单 worker CPU 的真实 `Model.fit()` 控制/停止/恢复对照；指南还记录一条 PyTorch CUDA 对照，但 CUDA 不在这些常规 CPU job 中执行。 | 多 worker/分布式策略；所有 Keras/backend 版本组合；GPU 结论不能仅由 CPU job 推出。 |
| **JAX / Optax** | `tests/integration/test_optax_training.py`、`tests/unit/test_optax_adapter.py` | **CI A**：`jax-keras-optax` job 在 CPU 运行 JIT 训练和 adapter 场景。 | SGD/AdamW 小型 CPU JIT loop 的受治理 LR、停止和 native Optax checkpoint 恢复；文件还包含双进程 CPU collective/restart 场景。 | GPU、多主机 JAX 的完整生产适配；任意 scheduled LR（项目会拒绝没有明确 binding 的 schedule）。 |
| **Ultralytics YOLO** | `tests/integration/test_foreign_framework_e2e.py` 中的真实 YOLO 场景；`tests/unit/test_yolo_control_plane.py` | **条件式**：`verify_foreign_trainers.py` 在安装 ultralytics + torch 时才执行真实探测；主 CI 没有独立 YOLO job，且其依赖默认未安装。另有默认模拟 demo。 | 源码包含 CPU/CUDA 条件式 LR、stop、source-weight/prefetch 和 native checkpoint 场景；实际支持范围以本次运行哪些用例未 skip 为准。 | 常规 CI 对这些真实场景的持续保证；未由源码用例说明为 uninterrupted-run 等价的恢复能力不得这样宣传；多 GPU 生产训练。 |
| **LLaMA-Factory** | `src/wetrain/integrations/llamafactory.py`、`tests/unit/test_unsloth_ms_swift_adapters.py`、`examples/llamafactory_wetrain_demo.py` | **模拟 / 协议复用**：主 CI 有 HF 基础路径，未发现独立 LLaMA-Factory 安装 job。 | callback 与 HF TrainerCallback 路径的组合及接线示例。 | LLaMA-Factory 自身版本、真实 SFT 生命周期、checkpoint 和恢复 parity 的专属 CI 证据。 |
| **Unsloth** | `src/wetrain/integrations/unsloth.py`、`tests/unit/test_unsloth_ms_swift_adapters.py`、`examples/unsloth_wetrain_demo.py` | **模拟 + 条件式 probe**：可选包存在时验证 import/attach；verify 脚本明确不在 CPU/macOS 自动执行真实 GPU SFT。 | callback 接口接线和基础探测。 | 真实 Unsloth/TRL GPU 训练、optimizer/control 消费 parity、训练中恢复的常规 CI 证据。 |
| **ModelScope MS-Swift** | `src/wetrain/integrations/ms_swift.py`、`tests/unit/test_unsloth_ms_swift_adapters.py`、`examples/ms_swift_wetrain_demo.py` | **模拟 + 条件式**：可选包存在时 verify 脚本尝试注册和短 Trainer 路径；主 CI 未配置专用 job。 | callback 注册/接入的有限 smoke 证据，取决于 verify 输出。 | 固定版本矩阵、GPU SFT parity、各种 CLI/runtime 组合和多机恢复。 |
| **PyTRIO（远程 Post-Training SDK）** | `src/wetrain/integrations/pytrio.py`、`tests/unit/test_pytrio_adapter.py`、`examples/pytrio_wetrain_demo.py`、`examples/pytrio_grpo/`、`examples/pytrio_retool/`、`examples/pytrio_dpo/`、`examples/pytrio_rl_advanced/` | **模拟 + 条件式（已实测 8 类在线算法）**：主 CI 运行无 API Key 的协议级单测；已在真实 `pytrio==0.2.11` 远端集群完成 `Qwen/Qwen3.5-4B` LoRA 的 Async GRPO、6 轮 ReTool、LN-KL-DPO / SimPO / IPO / CPO、DAPO 与 GSPO 在线实测（SwanLab：[DPO 族](https://swanlab.cn/@isLinXu/wetrain-pytrio-dpo)、[ReTool](https://swanlab.cn/@isLinXu/wetrain-pytrio-retool/runs/2fxprfye)、[DAPO/GSPO](https://swanlab.cn/@isLinXu/wetrain-pytrio-rl)）。 | 真实 `Qwen/Qwen3.5-4B` 8 类后训练/RL 闭环（`importance_sampling` 与 `forward_backward_custom`）、`AdamParams` 受治理 LR 写回、协作式早停及远端 `save_state` + WeTrain sidecar 联合保存。 | 常规 CI 自动连接远端集群、OPD/OPSD/Search-R1/ALFWorld/Vision GRPO、以及长时大规模收敛收益证明。 |
| **DeepSpeed** | `tests/integration/test_deepspeed_endtoend.py`、`tests/integration/test_nccl_multi_gpu_smoke.py`、`src/wetrain/deepspeed_backend.py` | **条件式**：DeepSpeed 测试在包缺失时整组跳过；没有专门 DeepSpeed CI job。现有真实 CPU 端到端覆盖以 ZeRO Stage 0 为主，另有 Stage 2 配置构造检查。 | 有限的 real-engine 初始化与 Stage 0 CPU smoke；ZeRO 配置/部分 sidecar 权重路径。 | Stage 2/3 生产验证、ZeRO Stage >=2 optimizer state sidecar、真实多 GPU/Megatron 组合。 |

## 分布式证据边界

| 路径 | 当前检查 | 不能据此推导 |
|---|---|---|
| **CPU / Gloo 多进程** | 主 CI 安装 CPU PyTorch；distributed launcher、foreign synchronization、部分 HF/Optax 双进程路径有自动化覆盖。 | 所有 rank 故障模式、网络分区、长时稳定性、多节点部署和 GPU collective 性能。 |
| **NCCL 多 GPU（单机与 2 节点 × 2 卡 A100）** | `test_nccl_multi_gpu_smoke.py`、`scripts/verify_distributed_cluster.py --backend nccl`、`scripts/verify_a100_ddp_fsdp_recovery.py`、`scripts/verify_multinode_nccl.py`；详见 [A100 DDP/FSDP 实证](experiments/WeTrain_A100_DDP_FSDP_RECOVERY_2026-12-01.md)（单机 2–4 × A100-80GB 与 2 节点 × 2 卡 A100-80GB 上已实测 134.4M 参数 BF16 DDP/FSDP+DCP 联合恢复与跨节点故障传播）。常规 CI 仍设置 `CUDA_VISIBLE_DEVICES=""`，不会自动运行。 | 节点掉电/网络分区、弹性扩缩容、长时生产集群吞吐/稳定性或常规 CI 持续保障。 |
| **FSDP** | 除单机权重 gather / sidecar 单测外，已在单机 4 × A100-80GB 与跨节点 2 × 2 × A100-80GB NCCL 上通过 PyTorch 2.x DCP（`full_state_dict=False`）实测 134.4M 参数 BF16 `FULL_SHARD` 模型 + 分片 AdamW 优化器状态 + WeTrain sidecar 联合恢复（1.344 亿参数 `0.0` 最大绝对误差）。 | 泛化为所有 FSDP 策略、长时大规模真实语料训练或常规 CI 持续保障。 |
| **DeepSpeed ZeRO** | 条件式测试中包含真实 Stage 0 CPU smoke、配置检查及部分 backend 能力。 | Stage 2/3 optimizer-state 完整保存、GPU 多 rank 恢复和生产级吞吐/稳定性。 |

README 所写“尚未生产就绪”仍然是正确边界。自动 fallback 到 Gloo 只证明实际启用的 Gloo 路径，不能算作 NCCL 测试结果。

## 版本解释

CI 对 Hugging Face、Lightning、Keras、JAX/Optax 等可选依赖主要使用 `pyproject.toml` 的版本范围解析最新兼容依赖；除 TensorFlow CPU job 的显式 pin 等个别例外外，这不是完整的下限/上限兼容矩阵。某一次 CI 通过仅证明当次解析得到的版本组合。

对外发布集成结果时，建议附带：

1. WeTrain commit、Python、框架及关键依赖版本；
2. OS、CPU/GPU 型号、backend/strategy、world size；
3. 执行的具体用例和 pass/skip 数；
4. 训练更新数、native control 的消费值及 parity 比较对象；
5. checkpoint 由谁保存、恢复时匹配的 sidecar step，以及是否验证继续训练等价；
6. 未覆盖的 scheduler、数据预取、多 rank 和失败场景。

## 补充阅读

- [外部框架接入指南](integration-guide.md)
- [Backend conformance 证据结构](../src/wetrain/testing/backend_contract.py)
- [Backend capability 契约](../src/wetrain/capabilities.py)
- [CI workflow](../.github/workflows/ci.yml)
- [可选框架 smoke verifier](../scripts/verify_foreign_trainers.py)
