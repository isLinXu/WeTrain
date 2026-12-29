# Foreign callback 工作量声明接入

日期：2026-11-15

## 行为

`ForeignTrainerAdapter.report_step(data=...)` 原本已支持逐步记录 `work_units`
和 `work_unit_name`，但高层框架 callback 没有接收训练事件并写入这组数据的入口。
现在 HF 兼容 callback（含 LLaMA-Factory、Unsloth、MS-Swift）、PyTorch
Lightning、Keras 3 和 YOLO builder 接受可选 `work_unit_extractor`。统一的
`ForeignStepContext` 提供框架、step、epoch、指标及原生 callback 事件，提取器返回
`WorkUnit(count, name, scope=...)` 或 `None`。scope 可取 `global`/`rank_local`；单进程可省略；
分布式必须显式声明，避免相等的 rank-local batch 被误当成 global 数量。global 数量必须
为有限正数；rank-local 数量可为零，但各 rank 汇总后必须为有限正数。单位名不能为空。
`scope="global"` 表示每个 rank 提供相同的全局数量；`scope="rank_local"` 表示当前 rank
的局部数量，adapter 会在 control collective 中求和并记录规范化 global count。

提取只发生在训练观察点。HF 同一步重复日志、YOLO 同一 epoch 的重复边界通知以及
validation/evaluation observation 不会重复增加工作量。Optax 和 PyTorch Loop 仍可在
调用 `report_step(data=...)` 时直接声明工作量。

## 验证

依赖无关的单元测试覆盖共享上下文与输入校验、local/global count 语义、HF 训练/评估路由、
Lightning/Keras/YOLO 更新边界、state/harness scope 保留及 HF 系 builder 参数透传。
Lightning 和 Keras builder 测试用最小 callback 基类替代可选依赖，只验证 WeTrain 的构造和
转发路径，不代表真实框架执行验证。

定向命令：

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/unit/test_foreign_work_unit_extractors.py \
  tests/unit/test_foreign_adapters.py \
  tests/unit/test_harness_profiler.py \
  tests/unit/test_harness_benchmark.py \
  tests/unit/test_state_layers.py \
  tests/unit/test_profiling_callback.py \
  tests/unit/test_control_binding_builder_passthrough.py
```

结果：104 passed、1 skipped；跳过项为环境中缺少 Transformers 的 MS-Swift callback class 测试。真实两 rank CPU Gloo 运行完整 `tests/integration/test_foreign_batch_sync.py` 曾为 19 passed；最新的显式 scope 回归将工作量场景改为 HF callback extractor，并覆盖 local count 汇总、global count 保真，以及 global 不一致、rank 声明缺失和 scope 省略时两 rank 一致拒绝，单独重跑为 1 passed。该两 rank callback 场景使用模拟 Trainer 事件，不代表真实分布式 HF Trainer 执行。

真实 HF Trainer CPU 工作量回归 `test_real_hf_trainer_work_units_follow_token_count_logging_accumulation_and_prefetch` 在 Transformers 5.16.1 / PyTorch 2.5.1+cu124 下通过。它用 16 条变长、带 padding 的样本，启用 `include_num_input_tokens_seen="non_padding"`、`gradient_accumulation_steps=2`、`logging_steps=2` 和两个 DataLoader worker（默认异步预取）；提取器以 Trainer 的累计 token 数差值记录 WorkUnit，训练四个 optimizer step 后累计为 46 个非 padding token，观察点为 step 2 和 4。命令：

```bash
PYTHONPATH=src \
  python -m pytest \
  tests/integration/test_foreign_framework_e2e.py \
  -q -k real_hf_trainer_work_units_follow_token_count_logging_accumulation_and_prefetch
```

真实 Ultralytics YOLO CPU 工作量回归 `test_real_ultralytics_yolo_consumes_governed_source_weights` 在 Ultralytics 8.4.101 / PyTorch 2.5.1+cu124 下通过。测试在合成检测数据上运行 baseline、observe-only、手工 source-weight 控制和 Agent 控制；实际 batch sampler 每个 epoch 产出一批两张图，回调从已消费 sampler 轨迹提取图片数，observe-only 与 Agent 的 Bridge 历史均为 `[(1, 2), (2, 2)]`，并保留了原有参数、optimizer、loss 与来源采样对照。命令：

```bash
PYTHONPATH=src \
  python -m pytest \
  tests/integration/test_foreign_framework_e2e.py \
  -q -k real_ultralytics_yolo_consumes_governed_source_weights
```

`scripts/validate_dev.py --skip-tests` 通过：Ruff、162 个源码单元的 mypy 与 README 文档同步检查均通过。
`scripts/verify_foreign_trainers.py` 通过：13 passed、0 failed、15 skipped；跳过项为当前验证环境缺少的可选框架或硬件路径。

## 边界

WeTrain 不会从 batch size、序列长度或框架配置推断工作量。调用方需按实际预处理、梯度
累积、打包、prefetch 和分布式分片，返回该观察点准确代表的数量；分布式必须显式声明
`global` 或 `rank_local` scope。两 rank Gloo 已验证 local 计数求和、global 值不一致、rank
声明缺失以及省略 scope 时在 native-control-read preflight 前 fail-closed。关闭 `distributed_sync` 时拒绝
distributed work-unit evidence。真实 HF Trainer CPU 用例验证了非 padding token 计数、梯度累积、
两个 DataLoader worker 的异步预取和两步日志窗口；`log_every=1` 不会提高 HF 自身 `on_log` 频率。
真实 Ultralytics YOLO CPU 用例验证了真实训练循环消费的图片数与 WorkUnit 历史一致。现有用例不覆盖
packing、分布式 token 计数或 Lightning/Keras 等其他框架。错误声明仍可能使两个训练 run 不可比；它不证明数据顺序、模型
质量或策略收益。
提取器异常或非法数量会在 adapter 的 collective preflight/observe 阶段 fail-closed；分布式调用仍
要求所有 rank 到达同一个 callback 边界。
