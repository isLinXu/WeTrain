# CLAUDE.md — WeTrain

本仓库的 Claude Code / Claude 系 Agent 指引。

## 立刻遵守

1. 先读 [AGENTS.md](AGENTS.md)（仓库级约定）。
2. 涉及 WeTrain 开发、接入、调试、验证时，读取并遵循 Skill：
   - [.cursor/skills/wetrain/SKILL.md](.cursor/skills/wetrain/SKILL.md)
   - 需要架构细节时再读 `reference.md`；需要贴码时再读 `recipes.md`。
3. 默认使用 **中文** 与用户沟通。

## WeTrain 一句话

WeTrain 是 **训练控制平面**：观察 + Agent 决策 + 治理干预 + 记忆/回滚。  
**不要**把它实现成又一个 Trainer，也 **不要**接管 YOLO/HF/Unsloth/MS-Swift 的原生训练循环。

## 默认工作流

```text
理解目标 → 选择 Managed vs Bridge
→ 对照 integrations/agents 现有模式实现
→ 补测试 / 示例
→ 跑 scripts/verify_foreign_trainers.py 或聚焦 pytest
→ 仅在用户要求时 commit/push
```

## 高频入口

| 任务 | 命令或路径 |
|------|------------|
| 外国训练端批量验证 | `python scripts/verify_foreign_trainers.py` |
| 开发门控 | `python scripts/validate_dev.py` |
| 集成文档 | `docs/integration-guide.md` |
| 适配器代码 | `src/wetrain/integrations/` |
| 内置 Agent | `src/wetrain/agents/` |

## 输出期望

- 先给出架构选择（Managed / Bridge）与影响面
- 代码改动保持最小；适配器保持薄
- 明确区分 **simulated** 与 **real framework** 验证结果
- 不要声称未验证的多机/DeepSpeed 生产能力

## 镜像 Skill

若环境使用 `~/.claude/skills`，可同步使用同名 skill `wetrain`。  
以仓库内 `.cursor/skills/wetrain/` 为权威来源。
