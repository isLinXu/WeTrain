# AGENTS.md — WeTrain

本文件是所有编码 Agent（Cursor / Codex / Claude Code 等）在本仓库的工作约定。
详细操作手册见项目 Skill：`.cursor/skills/wetrain/SKILL.md`。

## 产品定义

**WeTrain 是 Agent-Native Training Control Plane（训练控制平面），不是 Trainer 替代品。**

- 外部框架持有：step loop、分布式引擎、原生 checkpoint
- WeTrain 提供：结构化状态、Agent 协同、干预治理、实验记忆、可回滚变更
- 默认安全写回：学习率；更大范围 mutation 必须有治理与明确契约

## 工作语言

- 默认用 **中文** 回复用户
- 代码、标识符、commit message 保持仓库既有风格（英文为主）

## 必读入口

| 场景 | 文档 / 路径 |
|------|-------------|
| 定位与能力 | `README.zh-CN.md` |
| 第一性原理 | `docs/WeTrain = Agent-native Training OS.md` |
| 外部框架接入 | `docs/integration-guide.md` |
| API | `docs/API_REFERENCE.md` |
| Skill | `.cursor/skills/wetrain/SKILL.md` |
| 源码 | `src/wetrain/` |
| 验证脚本 | `scripts/verify_foreign_trainers.py`, `scripts/validate_dev.py` |

## 架构选择（先选模式再写代码）

1. **Managed loop**：WeTrain 拥有循环 → `Experiment` / `TorchExperiment`
2. **Bridge / Foreign**：框架拥有循环 → `Experiment.bridge()` / `foreign_adapter()` / integrations/*
3. **多阶段 LR 策略**：优先 `StageMachineAgent`，不要把 WarmupLR + AdaptiveLR 叠在同一 resource 上互抢
4. **Agent 间共享**：策略状态走 `SharedAgentBus`（decide 前只读）；意图冲突走 blackboard；真正变更走 MutationProvider

优先 Bridge。不要把 YOLO / HF / Unsloth / MS-Swift 的训练循环 fork 进 WeTrain。

## 硬性约束

### 必须

- 改 integrations 时保持 adapter **薄**：observe → bridge → 安全 LR sync → 尊重 `should_stop`
- 需要 Agent 改 LR 时配置 `InterventionPolicy`，并绑定 `optimizer`
- 通过 `MutationProvider` 做变更；Agent 不直接抓完整 Runtime
- 本地验证优先：相关 pytest +（触及 foreign 时）`scripts/verify_foreign_trainers.py`
- 未 editable 安装时使用 `PYTHONPATH=src`

### 禁止

- 把 WeTrain 宣传成通用 Trainer / 已生产就绪的多机 NCCL / DeepSpeed Stage2/3（除非有证据）
- 在 foreign trainer 上做未约定的任意写回
- 未经用户明确要求就 `git commit` / `git push`
- 提交密钥、大数据权重、`.dumate/`、`.workbuddy/` 等无关产物
- 为了“好看”引入与训练控制无关的重型 UI/依赖

## 改动分层

| 层级 | 示例 | 期望 |
|------|------|------|
| 核心运行时 | `bridge.py`, `experiment.py`, `governance.py` | 高测试覆盖，谨慎破坏性变更 |
| Agent | `agents/`, `agent_orchestrator.py` | observe/decide/apply + 治理预算测试 |
| 集成 | `integrations/` | 可无可选依赖跑通的模拟路径 |
| 示例 / 文档 | `examples/`, `docs/` | 与代码同步，标明 simulated vs real |
| 工具脚本 | `scripts/` | 可重复、非交互、失败信息可读 |

## 验证清单（提交前或交付前）

- [ ] 相关单元/集成测试通过
- [ ] 若改 foreign 路径：`scripts/verify_foreign_trainers.py` 通过或说明 skip 原因
- [ ] 公共导出已更新（`__init__.py`）
- [ ] `docs/integration-guide.md` / README 表格在需要时已同步
- [ ] 诚实标注：模拟回调 vs 真实框架依赖

## 常用命令

```bash
pip install -e ".[dev]"
PYTHONPATH=src python examples/foreign_adapter_demo.py
python scripts/verify_foreign_trainers.py
python scripts/validate_dev.py --foreign
python scripts/validate_dev.py --full
pytest -q tests/unit/test_foreign_adapters.py
```

## 与 Skill / CLAUDE 的关系

- **Skill**（`.cursor/skills/wetrain/`）：具体决策树、清单、配方
- **CLAUDE.md**：Claude Code 入口，指向本文件与 Skill
- 冲突时以：用户当前指令 > 本 AGENTS.md > Skill 细节 > 旧文档
