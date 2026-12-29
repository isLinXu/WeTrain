# `src/wetrain/` 模块渐进式收敛规划

当前 `src/wetrain/` 根目录直接平铺了约 99 个 `.py` 模块，概念密度与新贡献者认知门槛较高。本规划记录**零破坏、分阶段**的模块收敛方案：每次迁移都在原导入路径保留轻量 re-export shim，确保 `from wetrain import ...` 与历史模块路径兼容，并在后续大版本统一清理废弃 shim。

## 已完成

- **`integrations/foreign/`**（原 `integrations/foreign.py`，1,346 行）：
  - `types.py`：`AppliedMutation`、`DEFAULT_SAFE_ACTIONS`、mixin 类型契约
  - `capabilities.py`：能力声明、绑定/hook 注册、原生控制读取
  - `checkpoint.py`：sidecar checkpoint 发布/恢复与分布式 payload 同步
  - `writeback.py`：受治理写回与恢复后原生控制重放
  - `adapter.py`：`ForeignTrainerAdapter` 生命周期（`report_step`、`report_evaluation`、`observe_error`、`native_training_session`、`finish`）
- **`wetrain/governance/`（15 个核心治理、安全、能力与沙箱模块，全部完成）**：
  - `policy.py`（原 `governance.py`）、`action_contract.py`、`capabilities.py`、`control_validation.py`、`rollback.py`、`rollback_guard.py`、`rsi_safety.py`、`safety_guards.py`、`safety_policies.py`、`supervisor.py`、`step_validation.py`、`sandbox.py`、`_sandbox_clone.py`、`mutation_handler.py`、`runtime_mutation_provider.py`；
  - `wetrain/governance/__init__.py` 保持与原 `wetrain.governance` 完全兼容；其余根目录模块保留薄 re-export shim。
- **`wetrain/memory/`（12 个记忆、产物、检查点与存储模块，全部完成）**：
  - `core.py`（原 `memory.py`）、`export.py`、`retrieval.py`、`store.py`、`outcome.py`、`task_profile.py`、`replay.py`、`reporting.py`、`artifacts.py`、`checkpoint.py`、`storage.py`、`_atomic_io.py`；
  - `wetrain/memory/__init__.py` 保持与原 `wetrain.memory` 完全兼容；其余根目录模块保留薄 re-export shim。
- **`wetrain/orchestration/`（14 个编排、多 Agent 协同、异步与 LLM 顾问模块，全部完成）**：
  - `agent_checkpoint.py`、`agent_orchestrator.py`、`agent_safety.py`、`agent_shared.py`、`async_agent.py`、`composer.py`、`composite.py`、`coordination.py`、`orchestrator_apply.py`、`orchestrator_base.py`、`orchestrator_decide.py`、`planner.py`、`rl_agents.py`、`llm.py`；
  - 根目录 `agent.py`（原即 `agents/` 兼容 shim）及上述 14 个原根目录模块均保留薄 re-export shim。
- **`wetrain/core/`（18 个运行时、实验构建器、训练循环、Bridge、状态、图与事件模块，全部完成）**：
  - `runtime.py`、`runtime_core.py`、`runtime_fields.py`、`runtime_types.py`、`training_loop.py`、`bridge.py`、`rl_bridge.py`、`experiment.py`、`goal.py`、`graph.py`、`state.py`、`state_layers.py`、`events.py`、`event_stream.py`、`callback.py`、`execution.py`、`protocols.py`、`schemas.py`；
  - `wetrain/core/__init__.py` 采用 PEP 562 `__getattr__` 懒加载，原根目录 18 个模块均保留显式 `__all__` 薄 re-export shim。
- **`wetrain/ops/`（10 个运维与搜索工具模块，全部完成）**：
  - `readiness.py`、`readiness_checks.py`、`readiness_scoring.py`、`spec_runner.py`、`specs.py`、`search.py`、`meta_search.py`、`decorators.py`、`learning_rate.py`、`adapters.py`；
  - `wetrain/ops/__init__.py` 采用 PEP 562 懒加载，原根目录 10 个模块保留薄 re-export shim。
- **`wetrain/torch/`（23 个 PyTorch、Codec、分布式与 DeepSpeed 模块，全部完成）**：
  - `torch_adapter.py`、`torch_agent_spec.py`、`torch_backend.py`、`torch_checkpoint.py`、`torch_components.py`、`torch_dataset_codec.py`、`torch_distributed.py`、`torch_loss.py`、`torch_loss_codec.py`、`torch_model_codec.py`、`torch_mutations.py`、`torch_optimizer_codec.py`、`torch_scheduler_codec.py`、`torch_step.py`、`torch_utils.py`、`deepspeed_backend.py`、`distributed.py`、`distributed_decision.py`、`distributed_mutation.py`、`launchers.py`、`data_state.py`、`loss_strategy.py`、`auxiliary_losses.py`；
  - `wetrain/torch/__init__.py` 严格采用 PEP 562 懒加载，保持核心零 PyTorch 依赖；原根目录 23 个模块保留薄 re-export shim。
- 既有独立子包：`agents/`、`autotrain/`、`backends/`、`cli/`、`dashboard/`、`harness/`、`integrations/`、`research/`、`server/`、`stability/`、`testing/`。

## 后续大版本清理（Shim 退役）

本轮规划的 **6 个领域子包 + `integrations/foreign/`（共 92 个模块）** 已全部完成收敛。根目录旧路径目前作为薄 re-export shim 维持 100% 向后兼容；后续可在下一个主版本周期分批发布 deprecation warning 并移除根目录兼容 shim。

当前 v0.6.x 的 API 分层、flat-module 冻结规则、私有 re-export 边界和退役顺序以 [public-api-surface.md](public-api-surface.md) 及其机器校验为准；本文保留分组迁移历史与实施约束。

## 迁移约束

1. 每批只迁一个子包，并在同一 PR 内跑通 `python scripts/validate_dev.py --full`。
2. 原根目录模块保留薄 re-export shim，直至下一主版本周期再移除。
3. 所有新增对外符号统一通过 `wetrain/__init__.py` 暴露，避免文档引导用户依赖深层私有路径。
