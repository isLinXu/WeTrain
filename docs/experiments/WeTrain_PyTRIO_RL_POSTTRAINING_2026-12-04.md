# WeTrain × PyTRIO Remote LLM Post-Training & RL Evidence (2026-12-04)

本文归档 WeTrain 控制平面（`PyTRIOControlAdapter` + `StageMachineAgent` + `InterventionPolicy.stage_machine`）接入真实 **PyTRIO**（`pytrio==0.2.11`）远端集群，在 **`Qwen/Qwen3.5-4B`（LoRA rank=8）** 上端到端跑通 **8 类后训练与强化学习算法** 的实测证据、SwanLab 云端链接与工程边界。

---

## 1. 运行环境与架构契约

| 项目 | 值 |
| --- | --- |
| PyTRIO SDK | `pytrio==0.2.11` |
| 本地 PyTorch（仅 `forward_backward_custom`） | `torch==2.15.0`（macOS ARM64 CPU） |
| 观测与实验追踪 | `swanlab==0.10.6`（云端同步） |
| 远端基座模型 | `Qwen/Qwen3.5-4B`（LoRA `rank=8`） |
| WeTrain 控制面入口 | `src/wetrain/integrations/pytrio.py`（`PyTRIOControlAdapter`, `build_pytrio_adapter`） |
| 安全写回边界 | 仅通过 `AdamParams` 受治理同步 `learning_rate`、协作式早停（`should_stop`）及远端 `save_state` + 本地 WeTrain sidecar 联合保存/恢复；不修改远端模型结构 |

---

## 2. 8 类在线实测总览

### 2.1 在线 RL 与 Agentic RL 族

| 算法 | 脚本入口 | 实测配置 | 核心实测结果 | SwanLab 云端链接 |
| --- | --- | --- | --- | --- |
| **Async GRPO**（+ 自定义 `verifier.py`） | [examples/pytrio_grpo/train_grpo_async.py](../../examples/pytrio_grpo/train_grpo_async.py) | `8 题 × 8 轨迹`，`max_tokens=192`，`2 steps` | Step 1 `reward=0.203`, Step 2 `reward=0.031`，自动跳过 `87.5%` 退化组，远端 `importance_sampling` 更新 + `save_state_async` 联合保存（`trio://<run-id>/weights/<checkpoint>`） | 本地模式运行（未传云端） |
| **ReTool（6 轮代码执行 Agentic RL）** | [examples/pytrio_retool/train_retool_async.py](../../examples/pytrio_retool/train_retool_async.py) | `2 题 × 4 轨迹 × 最多 6 轮`，本地剥离凭证 Python 沙箱，`2 steps` | Step 1 `T1: 0/2 (0%) → T2: 4/6 (66.7%)`（沙箱成功率 `100%`）；Step 2 触发 3 轮重试，observation token 严格置零（`trainable=1,023`, `masked=516`） | [retool-qwen35-4b-6turns](https://swanlab.cn/@isLinXu/wetrain-pytrio-retool/runs/2fxprfye) |
| **DAPO** | [examples/pytrio_rl_advanced/train_dapo_gspo.py](../../examples/pytrio_rl_advanced/train_dapo_gspo.py) | Dynamic Sampling（最多 6 候选组）+ Soft Overlong + Clip-Higher `[0.8, 1.28]` + Token-level PPO，`2 steps` | Dynamic Sampling 筛出 `eff_groups=1/6`（`oversample=3.0`），Soft Overlong `pen=-0.678/-0.924`，`forward_backward_custom_async` 更新 `ppo/train_tokens=1,023 / 904` | [dapo-qwen35-4b-wetrain](https://swanlab.cn/@isLinXu/wetrain-pytrio-rl/runs/lkebjegi) |
| **GSPO** | [examples/pytrio_rl_advanced/train_dapo_gspo.py](../../examples/pytrio_rl_advanced/train_dapo_gspo.py) | 序列级几何平均比率 + `[1-3e-4, 1+4e-4]` 窄裁剪 + 原始 batch 归一化分母，`8 题 × 6 轨迹`，`max_tokens=384` | `acc=60.4%`，`train_sequences=12/48`（`active=25%`），`gspo/seq_ratio_mean=1.000161`，`sequence_clip_fraction=83.3%`，`gspo/loss=-4.99e-5` | [gspo-8x6-qwen35-4b-wetrain](https://swanlab.cn/@isLinXu/wetrain-pytrio-rl/runs/h04l4tcg) |

### 2.2 离线偏好优化族（统一基于 `forward_backward_custom`）

入口：[examples/pytrio_dpo/train_dpo_custom.py](../../examples/pytrio_dpo/train_dpo_custom.py)，SwanLab 项目对比看板：https://swanlab.cn/@isLinXu/wetrain-pytrio-dpo

| 算法（`--objective`） | 超参配置 | 需要 Reference | 实测 Loss / Margin 变化 | 单步耗时 | SwanLab 云端链接 |
| --- | --- | --- | --- | --- | --- |
| **LN-KL-DPO** | `beta=0.1, kl=0.05` | 是 | `ln_dpo: 0.6929 → 0.6605`，`margin: +0.0004 → +0.0665` | `3–20s` | [ln-kl-dpo-qwen35-4b](https://swanlab.cn/@isLinXu/wetrain-pytrio-dpo/runs/q089t3qj) |
| **SimPO** | `beta=2.0, gamma=0.5, kl=0.0` | **否** | `loss: 0.0725 / 0.3022`，`acc=100%`，`margin=+3.28 / +1.57` | **`6.3–10.7s`** | [simpo-b2.0-g0.5-qwen35-4b](https://swanlab.cn/@isLinXu/wetrain-pytrio-dpo/runs/4pyy820d) |
| **IPO** | `beta=0.2, kl=0.02` | 是 | `loss: 6.2052 → 6.1738`，`acc=100%`，`margin: +0.0018 → +0.0031` | `16.1–25.4s` | [ipo-b0.2-kl0.02-qwen35-4b](https://swanlab.cn/@isLinXu/wetrain-pytrio-dpo/runs/m2fv3gha) |
| **CPO** | `beta=0.5, sft_w=1.0, kl=0.0` | **否** | `loss: 2.3844 / 2.7345`，`acc=100%`，`margin=+0.819 / +0.389` | `8.5–20.6s` | [cpo-b0.5-sft1.0-qwen35-4b](https://swanlab.cn/@isLinXu/wetrain-pytrio-dpo/runs/ishnjo23) |

---

## 3. 4 路契约一致性与 Matched A/B 因果验证

为验证 WeTrain 接入 PyTRIO 后真正发挥控制平面作用（而非日志壳），补充了两套验证：

1. **离线 4 路一致性契约测试**（[tests/unit/test_pytrio_conformance.py](../../tests/unit/test_pytrio_conformance.py)，**4 passed**）：覆盖 observe-only 零副作用、manual-vs-agent 控制等价、`KLDivergenceGuard` + `InterventionPolicy` 边界执行、以及 `save_state_and_publish_async` + `restore_state_async` 逐比特恢复等价。
2. **真实 `Qwen/Qwen3.5-4B` 6 步 Matched A/B/C 因果对比**（[examples/pytrio_dpo/ab_compare_wetrain_dpo.py](../../examples/pytrio_dpo/ab_compare_wetrain_dpo.py)，同模型/同数据/同激进初始 LR=`2e-4`，SwanLab 项目：https://swanlab.cn/@isLinXu/wetrain-pytrio-ab）：
   - **Arm A (`baseline-bare-pytrio`)**：固定 `2e-4`，Step 6 `ln_dpo=0.6279`, `margin=+0.1364`（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-ab/runs/54j9omo0)）
   - **Arm B (`wetrain-kl-governed`)**：`KLDivergenceGuard(max_kl=0.10)` 自动触发 4 次受治理降 LR（`2e-4 → 1e-4 → 5e-5 → 2.5e-5 → 1.25e-5`），Step 6 `ln_dpo=0.6107`（更优），`margin=+0.1746`（**+28%**）（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-ab/runs/n1ipwxxg)）
   - **Arm C (`wetrain-kl-guard-rollback`)**：验证真实远端中途回滚路径——实测发现 `pytrio==0.2.11` 禁止在已启动的 `TrainingClient` 上原地调用 `load_state()`，改为通过 `service_client.create_training_client_from_state_with_optimizer(path)` 重建客户端后成功完成 4 次在线回滚（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-ab/runs/reqxm0wz)），且同时验证了安全 checkpoint 应在 `optim_step` **之前**（或回滚到更早一步）保存。
3. **L4 跨 Run 自动寻优与实验记忆**（[examples/pytrio_autotrain_demo.py](../../examples/pytrio_autotrain_demo.py) + [tests/unit/test_pytrio_autotrain.py](../../tests/unit/test_pytrio_autotrain.py)）：
   - `run_foreign_autotrain` 驱动真实 `Qwen/Qwen3.5-4B` 在 `ln_kl_dpo`（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-autotrain/runs/6f52ar85)，`margin=+0.0015`）与 `simpo`（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-autotrain/runs/d1mwxrz9)，`margin=+1.5997`）之间自动选出 `simpo` 为最优方案，并将 2 条包含超参、指标与 SwanLab URL 的结构化 `MemoryRecord` 持久化至 `ExperimentMemory`。
4. **Pre-Commit Gate + Ping-Pong Safe Anchor 零污染拦截实证**（[src/wetrain/governance/pre_commit_gate.py](../../src/wetrain/governance/pre_commit_gate.py) + [examples/pytrio_dpo/verify_pre_commit_gate_live.py](../../examples/pytrio_dpo/verify_pre_commit_gate_live.py)，[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-ab/runs/m6idf8e9)）：
   - 与 Arm C 不同，本实验将安全锚点保存时机前移至 `optim_step` **之前**（双槽位 Ping-Pong 轮转），并在 `forward_backward_custom` 之后、`optim_step` 之前执行 `PreCommitGate` 预检。
   - **真实 `Qwen/Qwen3.5-4B` 6 步轨迹**（同激进初始 LR=`2e-4`，`max_kl=0.10`）：
     - Step 1–2 健康提交（`kl=0.00132 → 0.03312`, `loss=0.6931 → 0.6886`），Step 2 `optim_step` 前保存未污染锚点 `pre-step-2`。
     - Step 3 前向检测到 KL 爆炸至 `25,103.55`（`loss=1,255.70`）→ `PreCommitGate` 拒绝提交（`commit=False`），跳过有害 `optim_step`，直接回滚至 `pre-step-2` 并将 LR 减半至 `1e-4`。
     - Step 4 回滚后实测 **`kl=0.03312`, `loss=0.68861`**（较爆炸前零误差恢复，对比 Arm C 事后保存导致的 `25,103.55` 残留 KL 降低 **75 万倍**）。
     - Step 5 在 `lr=1e-4` 下仍触发 KL 跃升（`6,909.46`）→ 再次提交前拦截、回滚并降 LR 至 `5e-5`；Step 6 稳定收敛提交（`kl=0.03181`, `loss=0.68883`）。
5. **L1–L4 控制平面自动化认证与反事实影子分叉实证**（[src/wetrain/governance/certification.py](../../src/wetrain/governance/certification.py) + [src/wetrain/orchestration/shadow_fork.py](../../src/wetrain/orchestration/shadow_fork.py) + [examples/pytrio_dpo/verify_shadow_fork_live.py](../../examples/pytrio_dpo/verify_shadow_fork_live.py)，[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-ab/runs/02yn6tr5)）：
   - **自动化认证 CLI**：`python -m wetrain.governance.certification --adapter all` 在 `< 0.5s` 内完成 `pytrio` 与通用 `foreign` 两个控制平面的 L1–L4 全级一致性认证（全部 **PASS / L4**）。
   - **真实 `Qwen/Qwen3.5-4B` 并发影子分叉**：Step 1 保存共享远端锚点后，通过 `ShadowForkOrchestrator.run_async()` 并发派生 3 条分支（`lr=2e-4 / 5e-5 / 1e-5`）各向前试探 2 步（总耗时仅 ~23s）；约束 `kl_penalty <= 0.15` 自动淘汰 `aggressive_2e-4`（`kl=33.72`）与 `balanced_5e-5`（`kl=0.2906`），晋升 `conservative_1e-5`（`peak_kl=0.1126, margin=+0.0463`），主线零拷贝接管后 Step 4 持续收敛至 `ln_dpo=0.6661, margin=+0.0548, kl=0.1034, acc=100%`，并持久化 3 条反事实记录至 `ExperimentMemory`。
6. **Matched A/B GRPO Benchmark（Bare PyTRIO vs WeTrain Full Stack）**（[examples/pytrio_grpo/benchmark_wetrain_grpo.py](../../examples/pytrio_grpo/benchmark_wetrain_grpo.py)，SwanLab 项目：https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark）：
   - 同基座 `Qwen/Qwen3.5-4B`（LoRA `rank=8`）、同 16 题数学验证集、同 `steps=5, batch_size=4, group_size=6, max_tokens=256`：
     - **Arm A (`bare-pytrio-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/do2mqso9)）：5 步累计 `30/120` 有效轨迹（`25.0%`），退化组率 `75.0%`；Step 5 有效轨迹占比 `25.0%`（`6/24`）、退化组率 `75.0%`、Reward=`0.542`。
     - **Arm B (`wetrain-fullstack-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/sujomib5)）：集成 `RLVRCurriculumController` + `PreCommitGate` + `CollapseSpectralMonitor` + `PrimalDualController` + `FlightRecorder`；5 步累计 `36/116` 有效轨迹（`31.03%`，更少总采样获得多 20% 有效训练轨迹）。在冷启动扫完 16 题后的 **Step 5（课程后验生效首步）**：采样预算节省 **`16.7%`**（`20` vs `24`），有效可训练轨迹占比从 `25.0%` 跃升至 **`90.0%`（3.6×）**，退化组比例从 `75.0%` 骤降至 **`25.0%`**，同时 Reward 达 `0.550`，CoT 压缩比 `0.51–0.57`（零复读退化），且自动生成 `.wtflight.jsonl` 并完成零 GPU What-If Replay 验证。
   - **扩展至官方公开数据集 `openai/gsm8k`（`test` split 24 题 × 10 步 = 240 条轨迹/arm）**：
     - **Arm A (`gsm8k-bare-pytrio-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/hhqgyjaw)）：10 步平均 Pass Rate=`56.25%`，有效可训练轨迹 `72/240`（`30.0%`），退化组率 `70.0%`；后期 Step 7–10 平均 Reward=`62.50%`（Step 9 全部退化空转跳过更新）。
     - **Arm B (`gsm8k-wetrain-fullstack-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/hbg00gmr)）：10 步平均 Pass Rate 提升至 **`61.25%`（`+5.0%`）**，有效可训练轨迹增至 **`90/240`（`37.5%`，有效训练梯度样本 `+25.0%`）**，退化组率降至 **`62.5%`**；在课程后验生效的 **Step 7–10**，平均 Reward 跃升至 **`79.15%`（较 Bare `+16.65%`）**，连续 4 步零空转稳定提交（Step 10 有效轨迹占比达 **`75.0%`**），同时平均响应长度由 Step 4 峰值 `248.2` tokens 收敛至 Step 10 的 **`151.9` tokens**，CoT 压缩比全程稳定 `0.47–0.57`（零复读退化）。
   - **大规模 `openai/gsm8k` 长程 + 独立 Held-Out Test Set Pass@1 实证（`train` 48 题 × 24 步 = 1,152 条真实训练轨迹 + 独立 `test` split 32 题贪心评估）**：
     - **Arm A (`gsm8k-large24-bare-pytrio-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/ylqs7pys)）：Held-Out Pass@1 轨迹 **`62.5% (20/32) → 68.8% (22/32) → 84.4% (27/32)`**（Step 24 均长 `137.0` tokens）；有效可训练轨迹 `180/576`（`31.25%`），退化组率 `68.75%`，24 步中仅 `18` 步产生有效更新（6 步空转）。
     - **Arm B (`gsm8k-large24-wetrain-fullstack-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/9o7nvf80)）：同起点（`62.5%`）出发，**Step 12 Held-Out Pass@1 即达 `81.2% (26/32)`（较 Bare `+12.5%`）**，**Step 24 最终达 `87.5% (28/32)`（较 Bare `+3.1%`，较基座 `+25.0%`）** 且平均响应长度更紧凑（`125.4` tokens，较基座 `213.9` 缩短 `41.4%`）；有效可训练轨迹 **`240/576`（`41.67%`，较 Bare `+33.3%`）**，退化组率降至 **`58.33%`（`-10.4%`）**，24 步中 **`22` 步有效提交（`+22.2%`）**。
   - **高难度竞赛数学集 `HuggingFaceH4/MATH-500` + 独立 Held-Out Test Set Pass@1 实证（24 题 × 12 步 + 独立 24 题贪心评估，`max_tokens=384`）**：
     - **Arm A (`math500-comp12-bare-pytrio-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/yirgdixj)）：Held-Out Pass@1 从 `12.5% (3/24)` 升至 `25.0% (6/24)`（净增 `+12.5%`，Step 12 均长 `362.2` tokens）；总采样 `288` 条中仅 **`42` 条有效（`14.58%`）**，退化组率高达 **`85.42%`**，12 步中仅 `5` 步有效更新（Step 10–12 连续 3 步 `100%` 空转）。
     - **Arm B (`math500-comp12-wetrain-fullstack-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/ak4lrz8t)）：Held-Out Pass@1 从 `16.7% (4/24)` 跃升至 **`45.8% (11/24)`（净增 `+29.2%`，是 Bare 增幅的 `2.33×`；最终绝对领先 `+20.8%`）** 且均长更短（`330.6` tokens）；总采样缩减至 **`260` 条（节省 `9.7%` 算力）**，有效梯度样本增至 **`74` 条（占比 `28.46%`，效率 `1.95×`）**，退化组率降至 **`72.92%`（`-12.5%`）**，12 步中 **`9` 步有效更新（`+80.0%`，后半程 Step 7–12 连续 6/6 零空转）**。
   - **跨领域代码生成基准 `google-research-datasets/mbpp`（`sanitized / test` split，24 题 × 12 步 + 独立 24 题 Python 单元测试沙箱 Pass@1）**（[examples/pytrio_code_rl/mbpp_verifier.py](../../examples/pytrio_code_rl/mbpp_verifier.py)）：
     - **Arm A (`mbpp-code12-bare-pytrio-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/a70kbfpt)）：有效可训练轨迹 `144/288`（`50.0%`），退化组率 `50.0%`，Step 10 全退化空转（`11/12` 步更新），训练平均 Pass Rate `67.01%`，Held-Out Pass@1 `62.5% → 66.7%`。
     - **Arm B (`mbpp-code12-wetrain-fullstack-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/n92x7u85)）：有效可训练轨迹 **`180/288`（`62.5%`，较 Bare `+25.0%`）**，退化组率降至 **`37.5%`（`-12.5%`）**，**`12/12` 步 100% 零空转**（Step 11 达 `100%` 零退化），训练平均 Pass Rate 升至 **`69.10%`（`+2.09%`）**，Held-Out Pass@1 `62.5% → 66.7%`。
   - **代码生成金标准 `openai/openai_humaneval`（20 题 × 10 步 + 独立 20 题官方 `check(candidate)` 单元测试沙箱 Pass@1）**：
     - **Arm A (`humaneval-he10-bare-pytrio-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/0ed8kbd0)）：总采样 `240` 条中仅 `54` 条有效（`22.50%`），退化组率 `77.50%`，`7/10` 步有效更新；Held-Out Pass@1 从 `50.0%` 升至 `65.0%` 后回撤至 `60.0%`（`12/20`）。
     - **Arm B (`humaneval-he10-wetrain-fullstack-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/2fuy4a0j)）：同起点 `50.0%` 出发，**总采样缩减至 `212` 条（节省 `11.7%` 算力）**，有效梯度样本增至 **`78` 条（占比 `36.79%`，效率 `1.64×`、有效样本 `+44.4%`）**，退化组率降至 **`67.50%`（`-10.0%`）**，`9/10` 步有效更新（后半程 `5/5` 零空转），Held-Out Pass@1 单调稳步提升至 **`65.0%`（`13/20`，最终领先 `+5.0%`）**。
   - **科学推理基准 `allenai/ai2_arc`（`ARC-Challenge`，20 题 × 10 步 + 独立 20 题 Held-Out Pass@1）**：
     - **Arm A (`arc_challenge-arc10-bare-pytrio-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/l6el9xbw)）：有效可训练轨迹 `72/240`（`30.00%`），退化组率 `70.00%`，`7/10` 步有效更新；Held-Out Pass@1 `80.0% → 80.0% → 95.0%`（Step 10 均长 `154.6` tokens）。
     - **Arm B (`arc_challenge-arc10-wetrain-fullstack-grpo`)**（[SwanLab](https://swanlab.cn/@isLinXu/wetrain-pytrio-benchmark/runs/y5ct9ceo)）：有效可训练轨迹暴增至 **`138/240`（`57.50%`，较 Bare `+91.7%` / `1.92×`）**，退化组率骤降至 **`42.50%`（`-27.5%`）**，**`10/10` 步 100% 零空转**；Step 5 Held-Out Pass@1 即达 **`100.0%`（`20/20`，较 Bare `+20.0%`）**，Step 10 保持 **`95.0%`** 且平均推理长度缩短至 **`99.5` tokens（较 Bare 节省 `35.6%` 推理 Token）**。

---

## 4. 沉淀的工程经验与未验证边界

1. **SDK 真实签名以本地安装为准**：`pytrio==0.2.11` 的超时配置为 `trio.configure(request_timeout_seconds=600, actor_event_polling_timeout_seconds=600)`；异步 `forward_backward_async` / `forward_backward_custom_async` / `optim_step_async` / `save_state_async` 均为双 `await` 协议，`PyTRIOControlAdapter.save_state_and_publish_async()` 与 `restore_state_async()` 已内置兼容处理并优先调用 `load_state_with_optimizer_async`。
2. **控制面开销在远端 LLM 场景可忽略**：远端单步耗时 `3–50s`，WeTrain 本地受治理控制面开销占比 `< 0.5%`。
3. **未验证边界**：
   - 以上均为 1–3 步小批量端到端链路与控制闭环实证，不构成大规模 benchmark（如 GSM8K / AIME25 全量收敛）上的算法优劣排名；
   - 常规 GitHub CI 不配置 `PYTRIO_API_KEY` / `SWANLAB_API_KEY`，持续回归走协议级单测与 simulated client；
   - `OPD / OPSD / Search-R1 / ALFWorld / Vision GRPO` 尚未接入。
