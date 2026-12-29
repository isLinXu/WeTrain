# WeTrain A100 Multi-GPU NCCL DDP & FSDP Joint Recovery Evidence (2026-12-01)

本文记录在真实多卡 **NVIDIA A100-SXM4-80GB** 宿主机（`node-a`）上执行的 WeTrain 控制平面分布式验证结果，严格区分**已验证范围**与**未验证边界**。

主机名与 IP 已替换为文档示例值。复现时请在两台节点上将 MASTER_ADDR 设为主节点的可达地址。

## 1. 运行环境

| 项目 | 值 |
| --- | --- |
| 主机 | `node-a`（`node-a`, `eth1: 192.0.2.10`）与 `node-b`（`node-b`, `eth1: 192.0.2.11`），各 8 × NVIDIA A100-SXM4-80GB |
| 操作系统 | `Linux-5.4.250-2-velinux1u1-amd64-x86_64-with-glibc2.39` |
| Python | `3.13.2` |
| PyTorch / CUDA | `2.10.0+cu129`（NCCL 可用） |
| DeepSpeed | 未安装（相关项显式 `skipped`） |
| 复现脚本 | `scripts/verify_distributed_cluster.py`、`scripts/verify_a100_ddp_fsdp_recovery.py`、`scripts/verify_multinode_nccl.py`、`scripts/benchmark_lr_schedules.py`、`scripts/benchmark_real_corpus_lm.py` |

---

## 2. 4 × A100 134.4M 参数 BF16 DDP & FSDP+DCP 联合恢复

执行命令（`CUDA_VISIBLE_DEVICES=2,3,4,7`，`TMPDIR=/dev/shm/wetrain-tmp`）：

```bash
CUDA_VISIBLE_DEVICES=2,3,4,7 PYTHONPATH=src python scripts/verify_a100_ddp_fsdp_recovery.py \
  --scale gpt125m --world-size 4 --steps 10 --checkpoint-step 4 --bf16 --json
```

模型结构：12 层 Pre-Norm Transformer（`vocab_size=32000`, `d_model=768`, `nhead=12`, `dim_feedforward=3072`, `seq_len=128`, `batch_size=8`/rank），共 **134,404,608 参数（~134.4M）**，优化器为 `AdamW(lr=1e-3, weight_decay=0.01)`，开启 BF16 autocast 与 `clip_grad_norm_(1.0)`。受治理 Agent 在 step 4 与 step 6 分别将 LR 衰减为 `0.5x`。

### 2.1 FSDP（`FULL_SHARD`）+ PyTorch 2.x DCP 分片 Model & Optimizer 联合恢复

- 原生保存方式：`torch.distributed.checkpoint.save` / `load`（`StateDictOptions(full_state_dict=False)`，并行分片保存模型与 AdamW 优化器状态）+ `adapter.publish_checkpoint(step=4, required=True)`。
- 恢复方式：全新进程组 `dcp.load` + `adapter.restore_checkpoint(step=4)` + `adapter.restore_native_controls()` 重放 step 4 post-save 受治理 LR，续训 step 5..10。

| 指标 | 实测结果 |
| --- | --- |
| 状态 | **PASSED** |
| 消费 LR 轨迹（4 rank 完全一致） | `[0.001×4, 0.0005×2, 0.00025×4]`（`lr_parity=true`） |
| 干预计数（4 rank 完全一致） | `{"adjust_learning_rate": 2}`（`intervention_parity=true`） |
| **1.344 亿参数最大绝对误差（不中断 vs 恢复续训）** | **`0.0`**（逐比特一致） |
| Step 5..10 逐 step Loss（不中断 vs 恢复续训） | 6 步逐比特一致（`10.529236 → 10.566345 → 10.603088 → 10.572571 → 10.549866 → 10.561096`） |
| 单卡峰值显存 | `1.963 GB`（较 DDP `3.10 GB` 节省 36.7%） |
| 吞吐（不中断 / 恢复续训） | `9,123.1 tokens/s` / `14,323.5 tokens/s` |

### 2.2 DDP + NCCL + BF16 联合恢复

| 指标 | 实测结果 |
| --- | --- |
| 状态 | **PASSED** |
| 消费 LR 轨迹（4 rank 完全一致） | `[0.001×4, 0.0005×2, 0.00025×4]`（`lr_parity=true`） |
| 干预计数（4 rank 完全一致） | `{"adjust_learning_rate": 2}`（`intervention_parity=true`） |
| 跨 4 卡权重最大绝对误差（不中断 / 恢复后） | `0.0` / `0.0` |
| 1.344 亿参数最大绝对误差（不中断 vs 恢复续训） | `2.88e-4`（在 BF16 NCCL 容差 `1e-3` 内） |
| 单卡峰值显存 | `3.10 GB` |
| 吞吐（不中断 / 恢复续训） | `12,018.0 tokens/s` / `12,979.6 tokens/s` |

---

## 3. 2 节点 × 2 卡（4 × A100）跨节点 NCCL FSDP+DCP 联合恢复与故障传播

在两台物理机 `node-a`（`eth1: 192.0.2.10`, GPU `2,4`）与 `node-b`（`eth1: 192.0.2.11`, GPU `0,4`）上通过 `torchrun --nnodes=2 --nproc_per_node=2` 与共享存储执行：

```bash
# Node 0 (node-a) & Node 1 (node-b)
NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=eth1 GLOO_SOCKET_IFNAME=eth1 \
PYTHONPATH=src torchrun --nnodes=2 --nproc_per_node=2 --node_rank=<0|1> \
  --master_addr="${MASTER_ADDR:?set MASTER_ADDR}" --master_port=29611 \
  scripts/verify_multinode_nccl.py --shared-dir <shared_dir> --steps 6 --checkpoint-step 2 --bf16 --json
```

模型同为 12 层 GPT-2 Small Transformer（**134,404,608 参数**，BF16，AdamW，跨 2 节点 4 卡 FSDP `FULL_SHARD` + PyTorch 2.x DCP 全分片读写）。

### 3.1 `fsdp_multinode_joint_recovery`（跨节点联合恢复）

| 指标 | 实测结果 |
| --- | --- |
| 状态 | **PASSED**（`num_nodes=2`, `world_size=4`） |
| 节点列表 | `["node-a", "node-b"]` |
| 消费 LR 轨迹（2 节点 4 rank 完全一致） | `[0.001, 0.001, 0.0005, 0.0005, 0.00025, 0.00025]`（`lr_parity=true`） |
| 干预计数（2 节点 4 rank 完全一致） | `{"adjust_learning_rate": 2}`（`intervention_parity=true`） |
| **1.344 亿参数最大绝对误差（不中断 vs 恢复续训）** | **`0.0`**（跨节点逐比特一致） |
| Step 3..6 逐 step Loss（不中断 vs 恢复续训） | 4 步逐比特一致（`10.587158203125 → 10.541015625 → 10.55487060546875 → 10.5419921875`） |
| 单卡峰值显存 | `1.963 GB` |
| 吞吐（不中断 / 恢复续训） | `6,083.5 tokens/s` / `6,391.6 tokens/s` |

### 3.2 `multinode_fault_propagation`（跨节点非主节点异常传播）

- 在非主节点（Node 1, `node-b`）的 `rank 3` 上，于 `adapter.native_training_session()` 内注入 `RuntimeError`。
- **结果（PASSED）**：全部 4 个 rank（Node 0 `rank 0, 1` 与 Node 1 `rank 2, 3`）一致捕获异常，进入 `status="failed"` 且 `recovery_required=true`。

---

## 4. 真实语料 10.8M Causal Transformer LM 对照基准（单卡 A100 BF16）

为验证真实文本分布下的收敛表现与控制面开销，在 `node-a` 单卡 A100-SXM4-80GB 上运行 [scripts/benchmark_real_corpus_lm.py](../../scripts/benchmark_real_corpus_lm.py)：

- **语料**：Python 3.13 标准库源码与英文 docstring（文件级无泄漏切分：`394` 训练文件 / `8.47 MB`，`93` 验证文件 / `1.54 MB`）
- **模型与预算**：6 层 Pre-Norm Causal Byte Transformer LM（`10,844,160` 参数，BF16，AdamW，`seq_len=256`，`batch_size=32`，`300 steps` = `2.46M tokens/run`，每 10 步评估 16 个固定验证 batch，`seeds=7,11,19`）

### 4.1 `standard` 场景（`base_lr=1e-3`, `min_lr=1e-4`，修复周期性指标新鲜度与 `InterventionPolicy.stage_machine` 后）

| 策略 | Best Val Loss（mean ± std） | Best BPB | 吞吐（tokens/s） | 平均干预次数 | 相对基线 |
| --- | --- | --- | --- | --- | --- |
| **`wetrain_stage_eval_cadence`**（每 10 步上报） | **`2.46879 ± 0.02444`** | **`3.562`** | **`273,010`** | `4.0` | **3/3 胜 `cosine`（`Δ=-0.03116`），2/3 胜 `wsd`（`Δ=-0.00018`），吞吐达 `cosine` 96.7%** |
| `wsd` | `2.46897 ± 0.00819` | `3.562` | `287,662` | `0` | 静态调度最优基线 |
| `wetrain_plateau`（`patience=3`，自然评估次数） | `2.49140 ± 0.01614` | `3.594` | `207,584` | `2.0` | **3/3 胜 `cosine`（`Δ=-0.00855`）** |
| `cosine` | `2.49995 ± 0.01173` | `3.607` | `282,202` | `0` | 基线 |
| `wetrain_stage_machine`（每步上报） | `2.50213 ± 0.02448` | `3.610` | `197,830` | `21.67` | 较修复前（`2.61550`）大幅改善 `-0.113`，1/3 胜 `cosine` |

### 4.2 `aggressive_lr` 场景（`base_lr=4e-3`, `min_lr=1e-4`）

| 策略 | Best Val Loss（mean ± std） | Best BPB | 吞吐（tokens/s） | 平均干预次数 | 备注 |
| --- | --- | --- | --- | --- | --- |
| **`wetrain_stage_machine`**（每步上报） | **`2.51327 ± 0.01571`** | **`3.626`** | `203,672` | `22.0` | **本场景最优**：2/3 胜 `cosine`（`-0.00222`），2/3 胜 `wsd`（`-0.00492`），方差仅为 `wsd` 的 37% |
| `cosine` | `2.51549 ± 0.01505` | `3.629` | `296,052` | `0` | 基线 |
| `wsd` | `2.51820 ± 0.04234` | `3.633` | `298,551` | `0` | 跨 seed 方差放大（`±0.042`） |
| `wetrain_stage_eval_cadence`（每 10 步上报） | `2.60700 ± 0.04913` | `3.761` | **`292,243`** | `3.67` | 吞吐达 `cosine` 98.7%；高初始 LR 下需细粒度 warmup |
| `wetrain_plateau`（每步上报） | `2.61587 ± 0.03198` | `3.774` | `210,924` | `1.67` | 无 warmup 时高初始 LR 收敛偏弱 |

---

## 5. 其他同批次 A100 验证记录

1. **2 × A100 11.1M 参数 FP32 DDP & FSDP 联合恢复**：
   - DDP（6 步，step 2 中断恢复）：11,065,344 参数最大绝对误差 **`0.0`**，跨 rank 差异 **`0.0`**，消费 LR 与干预计数完全一致。
   - FSDP `FULL_SHARD`（4 步，step 2 中断恢复）：两卡消费 LR `[0.001, 0.001, 0.0005, 0.0005]` 与干预计数完全一致。
2. **2 × A100 & 4 × A100 NCCL 受治理控制与跨 Rank 故障传播**（`scripts/verify_distributed_cluster.py --backend nccl`）：
   - 2 卡与 4 卡 NCCL 受治理 LR 广播与协作式停止（`stop_step=4`）均 **PASSED**；
   - 2 卡 NCCL `native_training_session()` 单 rank 异常注入（rank 1 抛出 `RuntimeError`）精准传播至 rank 0，两卡一致进入 `status="failed"` 并置 `mutation_recovery_required=True`（**PASSED**）。
3. **单卡 A100 CUDA `tiny_lm` 调度基准**（`scripts/benchmark_lr_schedules.py --task tiny_lm --device cuda --seeds 7,11,19,23,29 --steps 150`）：
   - `cosine`: `2.72180 ± 0.07694`；`wsd`: `2.74013 ± 0.07816`；
   - `wetrain_plateau`: `2.71250 ± 0.08723`（vs cosine 3/5，vs wsd 5/5）；
   - `wetrain_stage_machine`: `2.71304 ± 0.08132`（vs cosine 4/5，vs wsd 5/5）。

---

## 6. 工程经验与未验证边界

- **FSDP 大规模 checkpoint 实践**：在 134M 参数 × 4 rank 下，使用 `StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)` 广播完整 AdamW optimizer state 易导致长时间阻塞；改用 PyTorch 2.x 官方 **DCP 全分片并行读写（`full_state_dict=False`）** 可快速完成且达成逐比特恢复等价。
- **跨节点 NCCL 网络配置**：在无可用 InfiniBand 设备的以太网集群上，若未显式禁用 IB，NCCL 会报错 `Could not find NET with id 0`；设置 `NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=eth1 GLOO_SOCKET_IFNAME=eth1` 后跨节点 FSDP+DCP 与异常传播稳定通过。
- **高速 GPU 循环的控制面开销与配置陷阱（真实语料实测发现与优化）**：
  1. **热路径 `TrainingState.__deepcopy__` 67× 提速（已修复）**：早期在 ~26 ms/step 的高速 A100 循环中，每步同步调用 `report_step()` 吞吐下降 ~27%–30%（`198k–228k` vs 裸基线 `282k–311k tokens/s`）。经 `cProfile` 定位，91% 开销源自 `copy.deepcopy(state)` 对不可变 `history` 元组列表与 `TypedLayer._known_fields` 的 $O(N^2)$ 递归深拷贝。为 `TrainingState` 与 `TypedLayer` 实现保持写入隔离的定制 `__deepcopy__` 后：
     - 本地 200 步 `observe_step()` 从 **`24.72 ms/step` 降至 `0.367 ms/step`（提速 67.4×）**；
     - A100 10.8M BF16 实测每步同步上报吞吐恢复至 **`305,010–305,945 tokens/s`（达裸 `cosine` 基线 97.9%–98.2%）**，eval 周期上报达 **`342,254 tokens/s`（达 `wsd` 98.9%）**。
  2. **周期性验证指标新鲜度（已修复）**：早期实现中 `TrainingState.metrics` 在非评估步滞留 `val_loss` 导致过早衰减；现已通过 `TrainingState.metric_is_fresh()` 在 `PlateauLRDecayAgent` 与 `StageMachineAgent` 中仅对新鲜评估步计数停滞。
  3. **`StageMachineAgent` Warmup 与外层冷却（已提供安全配对）**：新增 `InterventionPolicy.stage_machine(...)`（外层 `cooldown_steps=0`，由 Agent 内部负责 plateau 后冷却，同时保留 `max_calls`/`min_lr`/`max_lr`/`max_relative_change` 严格治理），修复前 `wetrain_stage_machine` 在 `standard` 下受阻断为 `2.61550`，修复后提升至 `2.50213`（`eval_cadence` 达 `2.46879`）。
- **未验证边界**：
  - 真实语料对比目前为 10.8M 参数、2.46M tokens/run 的中短程实验；尚未开展数十亿参数、十亿级 token 的大规模 LLM 预训练收益证明；
  - 分布式恢复验证仍基于合成 token 序列，尚未覆盖节点掉电/网络分区/长时多小时稳定性与弹性扩缩容（elastic rendezvous）；
  - 常规 GitHub CI 禁用 CUDA，这些证据属于按需在 GPU 宿主机执行的条件式实证；
  - DeepSpeed ZeRO Stage 2/3 未在宿主机安装，仍未建立生产级验证证据。
