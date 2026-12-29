# Contributing to WeTrain

感谢你对 WeTrain 的兴趣！本文档将帮助你快速参与到项目中。

## 开发环境设置

```bash
# 1. 克隆仓库
git clone https://github.com/isLinXu/WeTrain.git
cd WeTrain

# 2. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 3. 安装开发依赖
pip install -e ".[dev]"
pip install pytest ruff mypy

# 4. 验证环境
python -m pytest tests/unit -q
python -m ruff check src
python -m mypy src
```

## 代码规范

我们使用以下工具保证代码质量：

| 工具 | 用途 | 命令 |
|------|------|------|
| **ruff** | Lint 与导入排序 | `ruff check src` |
| **mypy** | 静态类型检查 | `mypy src` |
| **pytest** | 单元测试 | `pytest tests/unit -q` |

### 提交前必做检查清单

```bash
ruff check src --fix && mypy src && pytest tests/unit -q
```

所有检查必须 **0 错误** 才能提交。

## 提交信息规范

使用 [Conventional Commits](https://www.conventionalcommits.org/) 格式：

```
<type>: <简短描述>

<详细说明（可选）>

<关联 issue（可选）>
```

常用类型：
- `feat`: 新功能
- `fix`: 修复 bug
- `type`: 类型检查相关（mypy 修复）
- `refactor`: 重构
- `test`: 测试相关
- `docs`: 文档更新
- `ci`: CI/CD 配置

示例：
```
feat: 添加 ExponentialSmoothingLRAgent 统计预测 Agent

- 使用 Holt 线性趋势方法主动预测指标劣化
- 在趋势恶化 patience 步后提前降低学习率

Closes #123
```

## 分支策略

- `main`: 稳定分支，仅通过 PR 合并
- `feature/*`: 功能开发分支
- `fix/*`: Bug 修复分支
- `refactor/*`: 重构分支

##  Pull Request 流程

1. 从 `main` 创建新分支：`git checkout -b feature/my-feature`
2. 开发并确保所有检查通过
3. 提交并推送：`git push -u origin feature/my-feature`
4. 创建 Pull Request，描述变更内容和测试覆盖
5. 维护者审查并合并

## 测试指南

### 单元测试

```bash
pytest tests/unit -q
```

### 集成测试

```bash
pytest tests/integration -q
```

> 注意：集成测试包含多进程 DDP 测试，运行时间约 60-120 秒。

### 添加新测试

- 单元测试放在 `tests/unit/test_*.py`
- 集成测试放在 `tests/integration/test_*.py`
- 使用 `pytest.mark.integration` 标记集成测试

## 架构设计原则

贡献新功能时，请遵循以下原则：

1. **Agent 协议**：任何 Agent 必须遵循 `observe → decide → apply` 三段式生命周期
2. **MutationProvider 协议**：Agent 通过 `MutationProvider` 操作运行时，保持可测试和可沙箱预览
3. **Safety by Design**：新功能需考虑干预策略、回滚安全、数值边界
4. **Everything is Observable**：状态变更必须通过 `EventLog` 记录
5. **分层状态**：使用 `TrainingState` 的 `metrics/optimization/representation/runtime/data/diagnostics` 分层

## 报告问题

发现 bug 或有功能建议？请通过以下方式：

1. **GitHub Issues**: 提交 [Issue](https://github.com/isLinXu/WeTrain/issues)
2. **讨论区**: 在 [Discussions](https://github.com/isLinXu/WeTrain/discussions) 发起讨论

Issue 模板请包含：
- 问题描述
- 复现步骤
- 预期行为 vs 实际行为
- 环境信息（Python 版本、PyTorch 版本、OS）

## 社区行为准则

- 尊重所有贡献者，保持友善和建设性
- 接受建设性批评，专注于技术本身
- 优先考虑社区利益
- 欢迎新手，耐心解答问题

## 许可证

通过贡献代码，你同意将代码授权给项目使用的许可证（MIT / Apache-2.0）。
