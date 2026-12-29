# WeTrain Debt Fixes Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Address the highest-signal follow-up items from the 2026-05-24 analysis report without expanding the MVP scope.

**Architecture:** Keep fixes local to the owning modules: torch loss/weighting behavior in `torch_backend.py`, runtime helper cleanup in `runtime.py`, memory read performance in `memory.py`, and rollback layer restoration in `rollback_guard.py`. Use targeted tests before or alongside each change so existing public behavior remains stable.

**Tech Stack:** Python 3.10+, pytest, PyTorch where existing torch backend tests already require it.

---

### Task 1: Torch Per-Sample Loss

**Files:**
- Modify: `src/wetrain/torch_backend.py`
- Test: `tests/unit/test_torch_backend.py`

**Steps:**
1. Add tests proving non-MSE, non-cross-entropy losses call the configured loss function instead of silently using squared error.
2. Implement per-sample fallbacks by invoking reduction-aware loss functions when possible.
3. Preserve the existing cross-entropy optimized path.
4. Run the focused torch backend tests.

### Task 2: Hard Sample Weighting Hook

**Files:**
- Modify: `src/wetrain/torch_backend.py`
- Test: `tests/unit/test_torch_backend.py`

**Steps:**
1. Add a configurable per-sample weighting callable to the runtime config.
2. Update hard-sample mining to prefer an explicit user hook, then loss-derived weights, and only then a compatibility fallback.
3. Add tests for loss-derived weights and custom user weights.

### Task 3: Runtime Active Helper Cleanup

**Files:**
- Modify: `src/wetrain/runtime.py`
- Update references in `src/wetrain/*.py` if needed.

**Steps:**
1. Identify duplicate `_active_*` wrappers.
2. Replace internal calls with the public `active_*` methods.
3. Remove wrappers that no longer have callers.
4. Run existing runtime/training loop tests.

### Task 4: Memory Records Incremental Cache

**Files:**
- Modify: `src/wetrain/memory.py`
- Test: `tests/unit/test_memory.py`

**Steps:**
1. Add a small offset-based cache for `ExperimentMemory.records()`.
2. Re-read only appended JSONL bytes when the file grows.
3. Reset the cache if the file shrinks or is rotated.
4. Add a regression test that repeated reads do not duplicate records.

### Task 5: Rollback Layer Restore

**Files:**
- Modify: `src/wetrain/rollback_guard.py`
- Test: `tests/unit/test_rollback_guard.py`

**Steps:**
1. Add a test that restored training state layers remain typed layers.
2. Restore layer objects via the state coercion path instead of leaving transient plain dict layers.
3. Run rollback guard tests.

### Task 6: LLM Advisor Schema Validation

**Files:**
- Modify: `src/wetrain/agent.py`
- Test: `tests/unit/test_llm_advisor.py`

**Steps:**
1. Add tests for valid advice, malformed advice, unknown actions, nonnumeric learning rates, boolean learning rates, and out-of-range clamping.
2. Move `allowed_actions` to an instance-owned set with a conservative default.
3. Validate LLM advice through a small internal schema parser before constructing `AgentDecision`.
4. Run focused LLM advisor tests and the full test suite.

### Task 7: State History Query Coverage

**Files:**
- Test: `tests/unit/test_state_layers.py`

**Steps:**
1. Add tests for direct/layered history query fallback, sliding mean, trend, delta, min, max, and last.
2. Add tests for max-point retention and unsupported aggregation errors.
3. Run state layer tests.

### Task 8: Local and Cloud LLM Configuration

**Files:**
- Modify: `src/wetrain/llm.py`
- Modify: `src/wetrain/__init__.py`
- Modify: `README.md`
- Modify: `examples/deepseek_llm_advisor_demo.py`
- Create: `examples/local_llm_advisor_demo.py`
- Test: `tests/unit/test_llm.py`

**Steps:**
1. Add tests for environment overrides, cloud key requirements, local no-key mode, forced local key mode, and conditional authorization headers.
2. Add `LLMConfig.local(...)` and `LLMConfig.cloud(...)` constructors.
3. Allow default config to read `WETRAIN_LLM_BASE_URL`, `WETRAIN_LLM_MODEL`, and `WETRAIN_LLM_TIMEOUT_SECONDS`.
4. Omit `Authorization` headers for local no-key endpoints.
5. Document Ollama/LM Studio style local setup and cloud OpenAI-compatible setup.
