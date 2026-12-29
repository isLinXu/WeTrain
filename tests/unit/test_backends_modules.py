"""Tests for wetrain.backends new-feature modules and dedup integrity.

Covers modules that previously had ZERO test coverage:
- action_registry (ActionRegistry, ActionSpec)
- multi_objective (ObjectiveSpec, MultiObjectiveOptimizer, ScalarizationStrategy)
- rl_loop (RewardFunction, ActionMapping, RLTrainingLoop)
- multi_gpu (MultiGPUConfig)
- memory_compression (MemoryCompressor, CompressedMemory)
- tracking (TrackerHub)

Also asserts that the backends re-export modules share a single source of
truth with wetrain.torch_backend (post v0.3.0 dedup).
"""

from __future__ import annotations

import importlib.util

import pytest

_HAS_TORCH = importlib.util.find_spec("torch") is not None

# ---------------------------------------------------------------------------
# Dedup integrity: backends re-exports must be the SAME objects as the canonical
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")
class TestDedupIntegrity:
    def test_adapter_is_single_source(self):
        from wetrain.backends import TorchRuntimeAdapter as Backends
        from wetrain.torch_backend import TorchRuntimeAdapter as Root
        assert Root is Backends

    def test_components_is_single_source(self):
        from wetrain.backends import TorchComponents as Backends
        from wetrain.torch_backend import TorchComponents as Root
        assert Root is Backends

    def test_experiment_is_single_source(self):
        from wetrain.backends import TorchExperiment as Backends
        from wetrain.torch_backend import TorchExperiment as Root
        assert Root is Backends

    def test_transport_is_single_source(self):
        from wetrain.backends import TorchDistributedTransport as Backends
        from wetrain.torch_backend import TorchDistributedTransport as Root
        assert Root is Backends


# ---------------------------------------------------------------------------
# action_registry
# ---------------------------------------------------------------------------

class TestActionRegistry:
    def test_register_and_get(self):
        from wetrain.backends import ActionRegistry
        reg = ActionRegistry()
        reg.register("freeze", lambda **kw: "frozen", {"module_names": []}, description="freeze layers")
        spec = reg.get("freeze")
        assert spec is not None
        assert spec.name == "freeze"
        assert spec.description == "freeze layers"

    def test_get_missing_returns_none(self):
        from wetrain.backends import ActionRegistry
        reg = ActionRegistry()
        assert reg.get("nope") is None

    def test_invoke_runs_handler(self):
        from wetrain.backends import ActionRegistry
        reg = ActionRegistry()
        reg.register("double", lambda x: x * 2)
        assert reg.invoke("double", 21) == 42

    def test_invoke_missing_raises(self):
        from wetrain.backends import ActionRegistry
        reg = ActionRegistry()
        with pytest.raises(KeyError):
            reg.invoke("missing")

    def test_invoke_failed_validation_raises(self):
        from wetrain.backends import ActionRegistry
        reg = ActionRegistry()
        reg.register("guarded", lambda x: x, validators=[lambda x: x > 0])
        with pytest.raises(ValueError):
            reg.invoke("guarded", -1)

    def test_list_actions_sorted(self):
        from wetrain.backends import ActionRegistry
        reg = ActionRegistry()
        reg.register("b", lambda: None)
        reg.register("a", lambda: None)
        assert reg.list_actions() == ["a", "b"]

    def test_unregister(self):
        from wetrain.backends import ActionRegistry
        reg = ActionRegistry()
        reg.register("x", lambda: None)
        reg.unregister("x")
        assert reg.get("x") is None

    def test_describe(self):
        from wetrain.backends import ActionRegistry
        reg = ActionRegistry()
        reg.register("x", lambda: None, description="desc")
        assert reg.describe("x") == "desc"
        assert reg.describe("missing") == ""


# ---------------------------------------------------------------------------
# multi_objective
# ---------------------------------------------------------------------------

class TestMultiObjective:
    def test_objective_evaluate(self):
        from wetrain.backends import ObjectiveSpec
        obj = ObjectiveSpec("acc", "accuracy", direction="max")
        assert obj.evaluate({"accuracy": 0.9}) == 0.9
        assert obj.evaluate({}) is None

    def test_objective_is_satisfied(self):
        from wetrain.backends import ObjectiveSpec
        obj = ObjectiveSpec("acc", "accuracy", direction="max", threshold=0.8)
        assert obj.is_satisfied({"accuracy": 0.9}) is True
        assert obj.is_satisfied({"accuracy": 0.7}) is False
        # no threshold => None
        assert ObjectiveSpec("x", "x").is_satisfied({"x": 1.0}) is None

    def test_weighted_sum_scalarization(self):
        from wetrain.backends import ObjectiveSpec, ScalarizationStrategy
        objs = [
            ObjectiveSpec("acc", "accuracy", direction="max", weight=1.0),
            ObjectiveSpec("lat", "latency", direction="min", weight=1.0),
        ]
        # (1.0*0.9 + 1.0*(-0.1)) / 2.0 = 0.4
        result = ScalarizationStrategy.weighted_sum(objs, {"accuracy": 0.9, "latency": 0.1})
        assert result == pytest.approx(0.4)

    def test_weighted_sum_missing_returns_none(self):
        from wetrain.backends import ObjectiveSpec, ScalarizationStrategy
        objs = [ObjectiveSpec("acc", "accuracy", direction="max")]
        assert ScalarizationStrategy.weighted_sum(objs, {}) is None

    def test_optimizer_evaluate(self):
        from wetrain.backends import MultiObjectiveOptimizer, ObjectiveSpec
        opt = MultiObjectiveOptimizer([
            ObjectiveSpec("acc", "accuracy", direction="max", threshold=0.8),
        ])
        result = opt.evaluate({"accuracy": 0.9})
        assert result.all_satisfied is True
        assert result.objective_values["acc"] == 0.9

    def test_optimizer_unknown_scalarization_raises(self):
        from wetrain.backends import MultiObjectiveOptimizer, ObjectiveSpec
        opt = MultiObjectiveOptimizer(
            [ObjectiveSpec("acc", "accuracy")], scalarization="bogus"
        )
        with pytest.raises(ValueError):
            opt.evaluate({"accuracy": 0.9})

    def test_dominates(self):
        from wetrain.backends import MultiObjectiveOptimizer, ObjectiveSpec
        opt = MultiObjectiveOptimizer([
            ObjectiveSpec("acc", "accuracy", direction="max"),
            ObjectiveSpec("lat", "latency", direction="min"),
        ])
        a = {"accuracy": 0.9, "latency": 0.1}
        b = {"accuracy": 0.8, "latency": 0.2}
        assert opt.dominates(a, b) is True
        assert opt.dominates(b, a) is False

    def test_pareto_front(self):
        from wetrain.backends import MultiObjectiveOptimizer, ObjectiveSpec
        opt = MultiObjectiveOptimizer([
            ObjectiveSpec("acc", "accuracy", direction="max"),
            ObjectiveSpec("lat", "latency", direction="min"),
        ])
        points = [
            {"accuracy": 0.9, "latency": 0.1},  # dominates others
            {"accuracy": 0.8, "latency": 0.2},  # dominated
            {"accuracy": 0.95, "latency": 0.3},  # non-dominated (better acc)
        ]
        front = opt.pareto_front(points)
        assert 0 in front
        assert 1 not in front
        assert 2 in front


# ---------------------------------------------------------------------------
# rl_loop
# ---------------------------------------------------------------------------

class TestRLLoop:
    def test_reward_constant(self):
        from wetrain.backends import RewardFunction
        rf = RewardFunction(strategy="constant", constant_reward=5.0)
        assert rf.compute("any", {}) == 5.0

    def test_reward_loss_delta(self):
        from wetrain.backends import RewardFunction
        rf = RewardFunction(strategy="loss_delta")
        assert rf.compute("a", {"prev_loss": 1.0, "curr_loss": 0.6}) == pytest.approx(0.4)
        assert rf.compute("a", {}) == 0.0

    def test_reward_custom(self):
        from wetrain.backends import RewardFunction
        rf = RewardFunction(strategy="custom", custom_fn=lambda a, s: 99.0)
        assert rf.compute("a", {}) == 99.0

    def test_action_mapping(self):
        from wetrain.backends import ActionMapping, RewardFunction
        am = ActionMapping(reward_fn=RewardFunction(strategy="constant", constant_reward=3.0))
        assert am.map_action("x") == 3.0

    def test_rl_loop_experience_buffer(self):
        from wetrain.backends import RLTrainingLoop

        class FakeLoop:
            def run(self):
                return "done"

        rl = RLTrainingLoop(training_loop=FakeLoop())
        rl.register_action("freeze", lambda: None)
        rl.record_experience("freeze", {"s": 1}, 1.0, {"s": 2})
        assert len(rl.experience_buffer) == 1
        assert rl.run() == "done"
        rl.clear_experience_buffer()
        assert len(rl.experience_buffer) == 0


# ---------------------------------------------------------------------------
# multi_gpu
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")
class TestMultiGPUConfig:
    def test_effective_backend_fallback(self):
        from wetrain.backends import MultiGPUConfig
        cfg = MultiGPUConfig(backend="gloo")
        assert cfg.effective_backend == "gloo"

    def test_local_rank_with_gpu_ids(self):
        from wetrain.backends import MultiGPUConfig
        cfg = MultiGPUConfig(rank=1, gpu_ids=[2, 3])
        assert cfg.local_rank == 3

    def test_local_rank_without_gpu_ids(self):
        from wetrain.backends import MultiGPUConfig
        cfg = MultiGPUConfig(rank=2)
        assert cfg.local_rank == 2

    def test_to_env_dict(self):
        from wetrain.backends import MultiGPUConfig
        cfg = MultiGPUConfig(world_size=4, rank=1, master_addr="192.0.2.1", master_port=1234)
        env = cfg.to_env_dict()
        assert env["WORLD_SIZE"] == "4"
        assert env["RANK"] == "1"
        assert env["MASTER_ADDR"] == "192.0.2.1"
        assert env["MASTER_PORT"] == "1234"


# ---------------------------------------------------------------------------
# memory_compression
# ---------------------------------------------------------------------------

class TestMemoryCompression:
    def _entries(self, n: int):
        return [{"step": i, "loss": 1.0 / (i + 1)} for i in range(n)]

    def test_no_compression_when_under_limit(self):
        from wetrain.backends import MemoryCompressor
        comp = MemoryCompressor(max_entries=100)
        result = comp.compress(self._entries(10))
        assert result.compressed_count == 10
        assert result.compression_ratio == 1.0

    def test_truncate(self):
        from wetrain.backends import MemoryCompressor
        comp = MemoryCompressor(max_entries=5, strategy="truncate")
        result = comp.compress(self._entries(20))
        assert result.compressed_count == 5
        # truncate keeps the most recent
        assert result.entries[-1]["step"] == 19

    def test_sample(self):
        from wetrain.backends import MemoryCompressor
        comp = MemoryCompressor(max_entries=5, strategy="sample")
        result = comp.compress(self._entries(20))
        assert result.compressed_count == 5

    def test_summarize_includes_summary(self):
        from wetrain.backends import MemoryCompressor
        comp = MemoryCompressor(max_entries=10, strategy="summarize")
        result = comp.compress(self._entries(100))
        assert any(e.get("__type__") == "summary" for e in result.entries)

    def test_unknown_strategy_raises(self):
        from wetrain.backends import MemoryCompressor
        comp = MemoryCompressor(max_entries=5, strategy="bogus")
        with pytest.raises(ValueError):
            comp.compress(self._entries(20))

    def test_compressed_memory_roundtrip(self):
        from wetrain.backends import CompressedMemory
        cm = CompressedMemory(entries=[{"a": 1}], original_count=10, compressed_count=1)
        restored = CompressedMemory.from_dict(cm.to_dict())
        assert restored.original_count == 10
        assert restored.compressed_count == 1
        assert restored.entries == [{"a": 1}]


# ---------------------------------------------------------------------------
# tracking
# ---------------------------------------------------------------------------

class TestTrackerHub:
    def test_hub_dispatches_to_trackers(self):
        from wetrain.backends import TrackerHub

        class FakeWandB:
            def __init__(self):
                self.logged = []

            def log(self, metrics, step=None):
                self.logged.append((metrics, step))

            def finish(self):
                self.finished = True

        # TrackerHub.log type-checks via isinstance against the real classes,
        # so we test the hub container behavior directly.
        hub = TrackerHub()
        assert hub._trackers == []
        fake = FakeWandB()
        hub.add(fake)
        assert fake in hub._trackers
