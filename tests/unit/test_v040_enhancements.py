"""Tests for v0.4.0 enhancements: FSDP, stateful FSM, LLM retry/budget, storage backends."""

from __future__ import annotations

import json
import time
from unittest.mock import MagicMock, patch

import pytest

from wetrain import (
    AgentState,
    ExecutionConfig,
    FSDPConfig,
    GradientCheckpointingConfig,
    InMemoryStorageBackend,
    LocalStorageBackend,
    StorageBackend,
    StorageConfig,
)
from wetrain.agents.base import _AGENT_STATE_TRANSITIONS
from wetrain.agents.llm import LLMAdvisorAgent
from wetrain.agents.modules import FreezeModuleAgent
from wetrain.agents.strategy import CurriculumAgent
from wetrain.agents.training import AdaptiveLRAgent
from wetrain.core.graph import Graph, GraphNode
from wetrain.core.state import TrainingState
from wetrain.orchestration.rl_agents import EntropyCollapseAgent, KLDivergenceGuard

# ── FSDP Config Tests ──────────────────────────────────────────────────


class TestFSDPConfig:
    def test_default_values(self) -> None:
        cfg = FSDPConfig()
        assert cfg.shard_strategy == "full"
        assert cfg.wrap_min_num_params == 0
        assert cfg.use_orig_params is True
        assert cfg.mixed_precision is None

    def test_custom_values(self) -> None:
        cfg = FSDPConfig(
            shard_strategy="shard_grad_op",
            wrap_min_num_params=1_000_000,
            use_orig_params=False,
            mixed_precision="bf16",
        )
        assert cfg.shard_strategy == "shard_grad_op"
        assert cfg.mixed_precision == "bf16"

    def test_to_dict(self) -> None:
        cfg = FSDPConfig(shard_strategy="no_shard", mixed_precision="fp16")
        d = cfg.to_dict()
        assert d["shard_strategy"] == "no_shard"
        assert d["mixed_precision"] == "fp16"


class TestGradientCheckpointingConfig:
    def test_default_disabled(self) -> None:
        cfg = GradientCheckpointingConfig()
        assert cfg.enabled is False
        assert cfg.checkpoint_layers is None
        assert cfg.use_rng is True

    def test_custom(self) -> None:
        cfg = GradientCheckpointingConfig(
            enabled=True,
            checkpoint_layers={"layer.0", "layer.1"},
            use_rng=False,
        )
        assert cfg.enabled is True
        assert len(cfg.checkpoint_layers) == 2

    def test_to_dict(self) -> None:
        cfg = GradientCheckpointingConfig(enabled=True, checkpoint_layers={"a"})
        d = cfg.to_dict()
        assert d["enabled"] is True


class TestExecutionConfigFSDP:
    def test_fsdp_mode(self) -> None:
        cfg = ExecutionConfig(mode="fsdp", fsdp_config=FSDPConfig())
        assert cfg.mode == "fsdp"
        assert cfg.fsdp_config is not None

    def test_effective_backend_fsdp(self) -> None:
        cfg = ExecutionConfig(mode="fsdp")
        # Should prefer NCCL for FSDP
        backend = cfg.effective_backend()
        assert backend in {"nccl", "gloo"}

    def test_gradient_checkpointing_config(self) -> None:
        gc = GradientCheckpointingConfig(enabled=True)
        cfg = ExecutionConfig(gradient_checkpointing=gc)
        assert cfg.gradient_checkpointing is not None
        assert cfg.gradient_checkpointing.enabled is True


# ── Stateful Agent FSM Tests ──────────────────────────────────────────


class TestAgentStateTransitions:
    def test_valid_transitions_from_idle(self) -> None:
        assert AgentState.OBSERVING in _AGENT_STATE_TRANSITIONS[AgentState.IDLE]

    def test_valid_transitions_from_observing(self) -> None:
        allowed = _AGENT_STATE_TRANSITIONS[AgentState.OBSERVING]
        assert AgentState.ACTING in allowed
        assert AgentState.IDLE in allowed

    def test_valid_transitions_from_acting(self) -> None:
        allowed = _AGENT_STATE_TRANSITIONS[AgentState.ACTING]
        assert AgentState.COOLDOWN in allowed
        assert AgentState.IDLE in allowed

    def test_valid_transitions_from_cooldown(self) -> None:
        allowed = _AGENT_STATE_TRANSITIONS[AgentState.COOLDOWN]
        assert AgentState.IDLE in allowed
        assert AgentState.OBSERVING in allowed

    def test_invalid_transition_raises(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1)
        with pytest.raises(ValueError, match="Invalid state transition"):
            agent.transition_to(AgentState.ACTING)  # IDLE → ACTING is invalid


class TestStatefulAgentFSM:
    def _make_state(self, step: int = 1, loss: float = 2.0) -> TrainingState:
        return TrainingState(step=step, status="running", metrics={"loss": loss})

    def _make_graph(self) -> Graph:
        return Graph().add_node(
            GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1})
        )

    def test_kl_guard_transitions_through_fsm(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1, cooldown_steps=2)
        s = self._make_state()
        s.metrics["kl_divergence"] = 0.5  # exceeds max_kl
        s.learning_rate = 0.1  # need learning_rate for decision

        # Must observe first to set _kl
        agent.observe(s)

        # Step 1: IDLE → OBSERVING (via _ready_to_act) → ACTING (via _mark_deciding)
        decision = agent.decide(self._make_graph(), s)
        assert decision is not None
        assert agent.agent_state is AgentState.ACTING

        # Apply: ACTING → COOLDOWN
        agent._mark_action_applied(s, "adjust_learning_rate")
        assert agent.agent_state is AgentState.COOLDOWN

    def test_kl_guard_no_action_transitions_to_idle(self) -> None:
        agent = KLDivergenceGuard(max_kl=0.1)
        s = self._make_state()
        s.metrics["kl_divergence"] = 0.05  # below max_kl, no action

        agent.observe(s)
        decision = agent.decide(self._make_graph(), s)
        assert decision is None
        # After _mark_no_action, should be IDLE (was OBSERVING → IDLE)
        assert agent.agent_state is AgentState.IDLE

    def test_entropy_collapse_agent_fsm(self) -> None:
        agent = EntropyCollapseAgent(min_entropy=0.1, cooldown_steps=1)
        s = self._make_state()
        s.metrics["entropy"] = 0.01  # below min_entropy

        agent.observe(s)
        decision = agent.decide(self._make_graph(), s)
        assert decision is not None
        assert agent.agent_state is AgentState.ACTING

    def test_curriculum_agent_fsm_no_action(self) -> None:
        agent = CurriculumAgent(trigger_loss=0.5, difficulty_scale=0.75)
        s = self._make_state(loss=0.3)  # below trigger

        decision = agent.decide(self._make_graph(), s)
        assert decision is None
        assert agent.agent_state is AgentState.IDLE

    def test_freeze_module_agent_fsm_no_action(self) -> None:
        agent = FreezeModuleAgent(
            module_names=["layer.0"],
            loss_threshold=1.0,
        )
        s = self._make_state(loss=0.5)  # below threshold
        s.diagnostics["frozen_parameter_names"] = []

        decision = agent.decide(self._make_graph(), s)
        assert decision is None
        assert agent.agent_state is AgentState.IDLE


# ── LLM Advisor Retry & Budget Tests ──────────────────────────────────


class TestLLMAdvisorRetry:
    def _make_state(self, step: int = 1) -> TrainingState:
        return TrainingState(step=step, status="running", metrics={"loss": 1.0})

    def _make_graph(self) -> Graph:
        return Graph().add_node(
            GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1})
        )

    def test_retry_on_failure(self) -> None:
        mock_client = MagicMock()
        mock_client.complete_json.side_effect = [
            ConnectionError("timeout"),
            {"action": "adjust_learning_rate", "reason": "test", "payload": {"learning_rate": 0.01}},
        ]
        agent = LLMAdvisorAgent(
            client=mock_client,
            max_retries=1,
            retry_base_delay=0.01,  # fast for testing
        )
        s = self._make_state()
        g = self._make_graph()

        decision = agent.decide(g, s)
        assert decision is not None
        assert decision.action == "adjust_learning_rate"
        assert mock_client.complete_json.call_count == 2

    def test_all_retries_exhausted(self) -> None:
        mock_client = MagicMock()
        mock_client.complete_json.side_effect = ConnectionError("timeout")
        agent = LLMAdvisorAgent(
            client=mock_client,
            max_retries=2,
            retry_base_delay=0.01,
        )
        s = self._make_state()
        g = self._make_graph()

        decision = agent.decide(g, s)
        assert decision is None
        assert mock_client.complete_json.call_count == 3  # 1 + 2 retries

    def test_token_budget_tracking(self) -> None:
        mock_client = MagicMock()
        mock_client.complete_json.return_value = {
            "action": "adjust_learning_rate",
            "reason": "test",
            "payload": {"learning_rate": 0.01},
        }
        agent = LLMAdvisorAgent(
            client=mock_client,
            token_budget=100,
        )
        assert agent.tokens_used == 0
        assert agent.tokens_remaining == 100
        assert not agent.budget_exhausted

        s = self._make_state()
        g = self._make_graph()
        agent.decide(g, s)

        assert agent.tokens_used > 0
        assert not agent.budget_exhausted  # Still under budget

    def test_token_budget_exhausted(self) -> None:
        mock_client = MagicMock()
        mock_client.complete_json.return_value = {
            "action": "adjust_learning_rate",
            "reason": "test",
            "payload": {"learning_rate": 0.01},
        }
        agent = LLMAdvisorAgent(
            client=mock_client,
            token_budget=1,  # Very small budget
        )
        s = self._make_state()
        g = self._make_graph()

        # First call uses budget
        agent.decide(g, s)
        assert agent.budget_exhausted

        # Second call should return None without calling LLM
        s.step = 2
        result = agent.decide(g, s)
        assert result is None

    def test_no_token_budget(self) -> None:
        agent = LLMAdvisorAgent(token_budget=None)
        assert agent.tokens_remaining is None
        assert not agent.budget_exhausted

    def test_rate_limiting(self) -> None:
        mock_client = MagicMock()
        mock_client.complete_json.return_value = {
            "action": "adjust_learning_rate",
            "reason": "test",
            "payload": {"learning_rate": 0.01},
        }
        agent = LLMAdvisorAgent(
            client=mock_client,
            min_call_interval=10.0,  # 10 seconds between calls
        )
        s = self._make_state()
        g = self._make_graph()

        # First call succeeds
        decision = agent.decide(g, s)
        assert decision is not None

        # Second call too soon — should be rate-limited
        s.step = 2
        decision = agent.decide(g, s)
        assert decision is None

    def test_plan_includes_budget_info(self) -> None:
        agent = LLMAdvisorAgent(token_budget=500, max_retries=3)
        plan = agent.plan(type("Goal", (), {"primary_metric": "loss"})())
        assert plan["token_budget"] == 500
        assert plan["max_retries"] == 3
        assert plan["tokens_used"] == 0


# ── Storage Backend Tests ──────────────────────────────────────────────


class TestInMemoryStorageBackend:
    def test_save_and_load(self) -> None:
        backend = InMemoryStorageBackend()
        uri = backend.save("test/key", b"hello")
        assert uri == "memory://test/key"
        assert backend.load("test/key") == b"hello"

    def test_load_missing(self) -> None:
        backend = InMemoryStorageBackend()
        assert backend.load("missing") is None

    def test_delete(self) -> None:
        backend = InMemoryStorageBackend()
        backend.save("key", b"data")
        assert backend.delete("key") is True
        assert backend.delete("key") is False

    def test_list_keys(self) -> None:
        backend = InMemoryStorageBackend()
        backend.save("a/1", b"x")
        backend.save("a/2", b"y")
        backend.save("b/1", b"z")
        assert backend.list_keys("a/") == ["a/1", "a/2"]
        assert backend.list_keys() == ["a/1", "a/2", "b/1"]

    def test_exists(self) -> None:
        backend = InMemoryStorageBackend()
        assert not backend.exists("key")
        backend.save("key", b"data")
        assert backend.exists("key")

    def test_save_and_load_json(self) -> None:
        backend = InMemoryStorageBackend()
        backend.save_json("config", {"lr": 0.01})
        result = backend.load_json("config")
        assert result == {"lr": 0.01}

    def test_clear(self) -> None:
        backend = InMemoryStorageBackend()
        backend.save("a", b"1")
        backend.save("b", b"2")
        backend.clear()
        assert backend.list_keys() == []


class TestLocalStorageBackend:
    def test_save_and_load(self, tmp_path: object) -> None:
        backend = LocalStorageBackend(str(tmp_path))  # type: ignore[arg-type]
        backend.save("checkpoints/step-1", b'{"loss": 0.5}')
        assert b'{"loss": 0.5}' in backend.load("checkpoints/step-1")  # type: ignore[operator]

    def test_load_missing(self, tmp_path: object) -> None:
        backend = LocalStorageBackend(str(tmp_path))  # type: ignore[arg-type]
        assert backend.load("missing") is None

    def test_delete(self, tmp_path: object) -> None:
        backend = LocalStorageBackend(str(tmp_path))  # type: ignore[arg-type]
        backend.save("key", b"data")
        assert backend.delete("key") is True
        assert backend.delete("key") is False

    def test_list_keys(self, tmp_path: object) -> None:
        backend = LocalStorageBackend(str(tmp_path))  # type: ignore[arg-type]
        backend.save("a/1", b"x")
        backend.save("a/2", b"y")
        assert "a/1" in backend.list_keys("a")

    def test_exists(self, tmp_path: object) -> None:
        backend = LocalStorageBackend(str(tmp_path))  # type: ignore[arg-type]
        assert not backend.exists("key")
        backend.save("key", b"data")
        assert backend.exists("key")

    def test_save_and_load_json(self, tmp_path: object) -> None:
        backend = LocalStorageBackend(str(tmp_path))  # type: ignore[arg-type]
        backend.save_json("config", {"lr": 0.01})
        result = backend.load_json("config")
        assert result == {"lr": 0.01}


class TestStorageConfig:
    def test_create_local_backend(self) -> None:
        config = StorageConfig(backend_type="local", root="/tmp/test-wetrain")
        backend = config.create_backend()
        assert isinstance(backend, LocalStorageBackend)

    def test_create_memory_backend(self) -> None:
        config = StorageConfig(backend_type="memory")
        backend = config.create_backend()
        assert isinstance(backend, InMemoryStorageBackend)

    def test_create_unknown_backend_raises(self) -> None:
        config = StorageConfig(backend_type="ftp")
        with pytest.raises(ValueError, match="Unknown storage backend type"):
            config.create_backend()

    def test_s3_config(self) -> None:
        config = StorageConfig(
            backend_type="s3",
            bucket="my-bucket",
            prefix="experiments/",
            endpoint_url="http://localhost:9000",
        )
        assert config.bucket == "my-bucket"
        assert config.prefix == "experiments/"

    def test_gcs_config(self) -> None:
        config = StorageConfig(
            backend_type="gcs",
            bucket="my-bucket",
            project="my-project",
        )
        assert config.project == "my-project"
