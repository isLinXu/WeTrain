from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from wetrain import (
    AdaptiveLRAgent,
    CurriculumAgent,
    EarlyStoppingAgent,
    EntropyCollapseAgent,
    Experiment,
    ExponentialSmoothingLRAgent,
    FreezeModuleAgent,
    GradientClipAgent,
    GradientExplosionGuard,
    GradientHealthAgent,
    GradientNoiseScaleAgent,
    HardSampleMiningAgent,
    InjectLoRAAgent,
    InterventionPolicy,
    KLDivergenceGuard,
    LLMAdvisorAgent,
    LossSpikeRollbackAgent,
    MultivariateCovarianceAgent,
    PlateauLRDecayAgent,
    PolicyPhase,
    RemoveLoRAAgent,
    RewardCollapseRollbackAgent,
    SchedulerGammaAgent,
    SharedPhaseAwareLRAgent,
    StageMachineAgent,
    SwitchOptimizerAgent,
    UnfreezeModuleAgent,
    WarmupLRAgent,
)
from wetrain.agents import AgentPolicyAdapter
from wetrain.core.runtime_core import _RuntimeCore
from wetrain.memory.outcome import MutationOutcome
from wetrain.orchestration.agent_checkpoint import (
    collect_agent_checkpoint_state,
    prepare_agent_checkpoint_restore,
    restore_agent_checkpoint_state,
)
from wetrain.orchestration.composite import CompositeAgent


def _stage_agent(*, warmup_steps: int = 1) -> StageMachineAgent:
    return StageMachineAgent(
        warmup_steps=warmup_steps,
        plateau_patience=1,
        recover_patience=3,
        aggressive_factor=0.5,
        cooldown_steps=0,
        start_lr=0.01,
        target_lr=0.1,
    )


def _experiment(name, artifacts, max_steps, agent):
    return (
        Experiment(name)
        .artifacts(artifacts)
        .optimizer("sgd", learning_rate=0.01)
        .agent(agent)
        .interventions(InterventionPolicy.learning_rate(max_calls=10, cooldown_steps=0))
        .goal(primary_metric="loss", max_steps=max_steps)
        .runtime(lambda _ctx: {"metrics": {"loss": 1.0}})
    )


def test_stage_machine_checkpoint_roundtrip_restores_policy_and_lifecycle():
    source = _stage_agent()
    source.phase = PolicyPhase.RECOVER
    source._anchored_target_lr = 0.1
    source._best_value = 0.8
    source._best_step = 4
    source._stall_steps = 2
    source._recover_entry_best = 0.9
    source._recover_entry_step = 5
    source._phase_history = [(0, "warmup"), (2, "plateau_watch"), (5, "recover")]
    source._recent_metrics = [0.9, 0.8]
    source._action_count = 3
    source._last_action = "adjust_learning_rate"
    source._last_action_step = 5

    payload = source.checkpoint_state()
    restored = _stage_agent(warmup_steps=7)
    restored.validate_checkpoint_state(payload)
    restored.load_checkpoint_state(payload)

    assert restored.checkpoint_state() == payload
    assert restored.warmup_steps == 1
    assert restored.phase is PolicyPhase.RECOVER
    assert restored.action_count == 3


def test_stage_machine_rejects_invalid_checkpoint_without_mutating_agent():
    agent = _stage_agent()
    before = agent.checkpoint_state()
    malformed = json.loads(json.dumps(before))
    malformed["policy_state"]["recent_metrics"] = [float("nan")]

    with pytest.raises(ValueError, match="recent_metrics"):
        agent.validate_checkpoint_state(malformed)

    assert agent.checkpoint_state() == before


def test_resumed_stage_machine_matches_uninterrupted_decision_state(tmp_path):
    reference_agent = _stage_agent()
    reference = _experiment("agent-reference", tmp_path, 4, reference_agent).run()

    first_agent = _stage_agent()
    first = _experiment("agent-resume", tmp_path, 3, first_agent).run()
    checkpoint = tmp_path / "agent-resume/checkpoints/step-00003.json"
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert payload["agent_state"]["schema_version"] == 3
    assert payload["agent_state"]["entries"][0]["state"]["policy_state"]["phase"] == "recover"

    resumed_agent = _stage_agent()
    resumed = _experiment("agent-resume", tmp_path, 4, resumed_agent).resume().run()

    assert first.state.step == 3
    assert reference.state.step == resumed.state.step == 4
    assert resumed_agent.checkpoint_state() == reference_agent.checkpoint_state()
    assert resumed.graph.get("optimizer").config["learning_rate"] == reference.graph.get("optimizer").config[
        "learning_rate"
    ]


def test_resume_rejects_changed_checkpointable_agent_topology_before_running(tmp_path):
    _experiment("agent-topology", tmp_path, 2, _stage_agent()).run()
    calls = []
    changed = (
        Experiment("agent-topology")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.01)
        .goal(primary_metric="loss", max_steps=3)
        .runtime(lambda _ctx: calls.append(True) or {"metrics": {"loss": 1.0}})
        .resume()
    )

    with pytest.raises(ValueError, match="Agent topology does not match"):
        changed.run()
    assert not calls


def test_agent_configuration_fingerprint_rejects_changed_policy_before_running(tmp_path):
    calls = []
    first = (
        Experiment("agent-config")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.01)
        .agent(GradientClipAgent(max_norm=1.0, trigger_norm=2.0))
        .goal(primary_metric="loss", max_steps=2)
        .runtime(lambda _ctx: {"metrics": {"loss": 1.0}})
    )
    first.run()

    changed = (
        Experiment("agent-config")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.01)
        .agent(GradientClipAgent(max_norm=0.5, trigger_norm=2.0))
        .goal(primary_metric="loss", max_steps=3)
        .runtime(lambda _ctx: calls.append(True) or {"metrics": {"loss": 1.0}})
        .resume()
    )

    with pytest.raises(ValueError, match="agent configuration does not match"):
        changed.run()
    assert not calls


def test_agent_checkpoint_v1_remains_readable_for_legacy_stateful_agents():
    class LegacyAgent:
        name = "legacy-agent"

        def __init__(self):
            self.count = 0

        def checkpoint_config(self):
            return None

        def checkpoint_state(self):
            return {"count": self.count}

        def validate_checkpoint_state(self, state):
            if not isinstance(state, dict) or set(state) != {"count"} or type(state["count"]) is not int:
                raise ValueError("invalid count")

        def load_checkpoint_state(self, state):
            self.validate_checkpoint_state(state)
            self.count = state["count"]

    source = LegacyAgent()
    source.count = 8
    legacy = {
        "schema_version": 1,
        "entries": [{
            "path": [0],
            "name": source.name,
            "class": f"{type(source).__module__}.{type(source).__qualname__}",
            "state": source.checkpoint_state(),
        }],
    }

    restored = LegacyAgent()
    prepared = prepare_agent_checkpoint_restore({"agent_state": legacy}, [restored])
    restore_agent_checkpoint_state(prepared)

    assert restored.count == 8


def test_agent_checkpoint_v1_migrates_only_when_embedded_configuration_matches():
    source = _stage_agent(warmup_steps=1)
    payload = collect_agent_checkpoint_state([source])
    assert payload is not None
    legacy = {"schema_version": 1, "entries": payload["entries"]}

    compatible = _stage_agent(warmup_steps=1)
    prepared = prepare_agent_checkpoint_restore({"agent_state": legacy}, [compatible])
    restore_agent_checkpoint_state(prepared)
    assert compatible.warmup_steps == 1

    changed = _stage_agent(warmup_steps=2)
    with pytest.raises(ValueError, match="legacy agent checkpoint has no matching configuration fingerprint"):
        prepare_agent_checkpoint_restore({"agent_state": legacy}, [changed])


def test_agent_checkpoint_v2_migrates_previous_flat_or_embedded_configuration():
    source = _stage_agent(warmup_steps=1)
    payload = collect_agent_checkpoint_state([source])
    assert payload is not None
    legacy = {
        "schema_version": 2,
        "topology": [{**payload["topology"][0], "config": None}],
        "entries": payload["entries"],
    }

    compatible = _stage_agent(warmup_steps=1)
    prepared = prepare_agent_checkpoint_restore({"agent_state": legacy}, [compatible])
    restore_agent_checkpoint_state(prepared)
    assert compatible.warmup_steps == 1

    changed = _stage_agent(warmup_steps=2)
    with pytest.raises(ValueError, match="agent configuration does not match"):
        prepare_agent_checkpoint_restore({"agent_state": legacy}, [changed])

    clip = GradientClipAgent(max_norm=1.0, trigger_norm=2.0)
    clip_payload = collect_agent_checkpoint_state([clip])
    assert clip_payload is not None
    flat_config = {**clip_payload["topology"][0], "config": {"max_norm": 1.0, "trigger_norm": 2.0}}
    migrated = {"schema_version": 2, "topology": [flat_config], "entries": []}
    assert prepare_agent_checkpoint_restore({"agent_state": migrated}, [clip]) == []


@pytest.mark.parametrize(
    ("agent", "updates"),
    [
        (WarmupLRAgent(4), {"_anchored_target_lr": 0.2, "_last_action_step": 3}),
        (
            EarlyStoppingAgent(patience=4),
            {"_best_value": 0.4, "_best_step": 7, "_last_seen_lr": 0.01, "_done": False},
        ),
        (
            PlateauLRDecayAgent(patience=2),
            {"_best_value": 0.3, "_best_step": 5, "_last_decay_step": 7, "decay_count": 2},
        ),
    ],
)
def test_safety_policy_checkpoint_restores_decision_state_and_config(agent, updates):
    for key, value in updates.items():
        setattr(agent, key, value)
    saved = agent.checkpoint_state()
    payload = collect_agent_checkpoint_state([agent])
    assert payload is not None

    if isinstance(agent, WarmupLRAgent):
        restored = WarmupLRAgent(4)
    elif isinstance(agent, EarlyStoppingAgent):
        restored = EarlyStoppingAgent(patience=4)
    else:
        restored = PlateauLRDecayAgent(patience=2)
    prepared = prepare_agent_checkpoint_restore({"agent_state": payload}, [restored])
    restore_agent_checkpoint_state(prepared)

    assert restored.checkpoint_state() == saved


def test_legacy_agent_checkpoint_without_fingerprint_rejects_configured_agent():
    configured = GradientClipAgent(max_norm=1.0)
    with pytest.raises(ValueError, match="legacy agent checkpoint has no matching configuration fingerprint"):
        prepare_agent_checkpoint_restore(
            {"agent_state": {"schema_version": 1, "entries": []}},
            [configured],
        )


def test_builtin_agents_with_constructor_options_register_configuration_fingerprints():
    agents = [
        AdaptiveLRAgent(),
        CurriculumAgent(1.0, 0.5),
        EntropyCollapseAgent(),
        EarlyStoppingAgent(),
        ExponentialSmoothingLRAgent(),
        FreezeModuleAgent(["encoder"], 1.0),
        GradientClipAgent(1.0),
        GradientExplosionGuard(max_trend=1.0),
        GradientHealthAgent(max_gradient_norm=1.0),
        GradientNoiseScaleAgent(),
        HardSampleMiningAgent(1.0, 2.0),
        InjectLoRAAgent(["projection"], 1.0),
        KLDivergenceGuard(max_kl=0.1),
        LLMAdvisorAgent(),
        LossSpikeRollbackAgent(spike_threshold=1.0),
        MultivariateCovarianceAgent(),
        PlateauLRDecayAgent(),
        RemoveLoRAAgent(["projection"], 1.0),
        RewardCollapseRollbackAgent(),
        SchedulerGammaAgent(1.0, 0.9),
        SharedPhaseAwareLRAgent(),
        StageMachineAgent(),
        SwitchOptimizerAgent("adam", 1.0),
        UnfreezeModuleAgent(["encoder"], 1.0),
        WarmupLRAgent(4),
    ]

    payload = collect_agent_checkpoint_state(agents)

    assert payload is not None
    assert all(node["config"] is not None for node in payload["topology"])


def test_policy_adapter_mutated_knob_uses_constructor_configuration_as_fingerprint():
    source = AdaptiveLRAgent(patience=3, reduce_factor=0.5)
    source_adapter = AgentPolicyAdapter(source, history_window=4)
    source.reduce_factor = 0.8  # an online policy update after construction
    payload = collect_agent_checkpoint_state([source])
    assert payload is not None

    restored = AdaptiveLRAgent(patience=3, reduce_factor=0.5)
    AgentPolicyAdapter(restored, history_window=4)
    prepared = prepare_agent_checkpoint_restore({"agent_state": payload}, [restored])
    restore_agent_checkpoint_state(prepared)

    assert source_adapter.updates == []
    assert restored.reduce_factor == 0.8


@pytest.mark.parametrize(
    ("agent", "restored"),
    [
        (GradientHealthAgent(max_gradient_norm=2.0), GradientHealthAgent(max_gradient_norm=2.0)),
        (GradientExplosionGuard(max_trend=1.0), GradientExplosionGuard(max_trend=1.0)),
        (
            LossSpikeRollbackAgent(spike_threshold=1.0),
            LossSpikeRollbackAgent(spike_threshold=1.0),
        ),
    ],
)
def test_safety_guards_restore_cooldown_state(agent, restored):
    agent._last_action_step = 6
    payload = collect_agent_checkpoint_state([agent])
    assert payload is not None

    prepared = prepare_agent_checkpoint_restore({"agent_state": payload}, [restored])
    restore_agent_checkpoint_state(prepared)

    assert restored._last_action_step == 6


@pytest.mark.parametrize(
    ("agent", "state_updates"),
    [
        (AdaptiveLRAgent(patience=2), {"_recent_losses": [1.0, 0.9]}),
        (
            ExponentialSmoothingLRAgent(),
            {"_level": 0.9, "_trend": -0.1, "_degradation_count": 2, "_trend_history": [-0.1, 0.02]},
        ),
        (GradientNoiseScaleAgent(window=3), {"_samples": [1.0, 1.5], "_high_noise_count": 2}),
        (MultivariateCovarianceAgent(window=3), {"_primary": [1.0, 1.2], "_secondary": [2.0, 3.0]}),
    ],
)
def test_policy_agent_checkpoint_restores_internal_state_and_configuration(agent, state_updates):
    for key, value in state_updates.items():
        setattr(agent, key, value)
    saved = agent.checkpoint_state()

    restored = type(agent)()
    restored.validate_checkpoint_state(saved)
    restored.load_checkpoint_state(saved)

    assert restored.checkpoint_state() == saved


def test_policy_adapter_state_and_mutated_knobs_survive_agent_resume():
    source_agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5)
    adapter = AgentPolicyAdapter(source_agent, learning_rate=0.1, history_window=3)
    outcome = MutationOutcome(
        action="adjust_learning_rate",
        agent_name=source_agent.name,
        applied_step=2,
        evaluated_step=5,
        metric_before=1.0,
        metric_after=1.5,
        trend_before=-0.1,
        trend_after=0.1,
        causal_effect=-0.2,
        confidence=1.0,
        category="harmful",
    )
    adapter.record_outcome(outcome)
    saved = source_agent.checkpoint_state()

    restored_agent = AdaptiveLRAgent()
    restored_adapter = AgentPolicyAdapter(restored_agent)
    restored_agent.validate_checkpoint_state(saved)
    restored_agent.load_checkpoint_state(saved)

    assert restored_agent.patience == source_agent.patience
    assert restored_agent.reduce_factor == source_agent.reduce_factor
    assert restored_adapter.outcomes[0].outcome_id == outcome.outcome_id
    assert restored_adapter.updates == adapter.updates


def test_llm_advisor_checkpoint_preserves_token_budget_and_cooldown_state():
    source = LLMAdvisorAgent(token_budget=120, min_call_interval=0.25)
    source._tokens_used = 80
    source._last_decision_step = 4
    source._predicted_confidence = 0.75
    source._last_call_time = time.monotonic() - 0.05
    saved = source.checkpoint_state()

    restored = LLMAdvisorAgent(token_budget=500, min_call_interval=1.0)
    restored.validate_checkpoint_state(saved)
    restored.load_checkpoint_state(saved)

    assert restored.tokens_used == 80
    assert restored.token_budget == 120
    assert restored._last_decision_step == 4
    assert restored._predicted_confidence == 0.75
    assert restored._last_call_time is not None
    assert saved["runtime"]["cooldown_remaining"] > 0


def test_nested_checkpointable_agent_is_restored_by_stable_child_path():
    source_child = _stage_agent()
    source_child.phase = PolicyPhase.RECOVER
    payload = collect_agent_checkpoint_state([CompositeAgent([_stage_agent(), source_child], name="policy-set")])
    assert payload is not None
    assert payload["entries"][1]["path"] == [0, 1]

    restored_child = _stage_agent()
    root = CompositeAgent([_stage_agent(), restored_child], name="policy-set")
    prepared = prepare_agent_checkpoint_restore({"agent_state": payload}, [root])
    restore_agent_checkpoint_state(prepared)

    assert restored_child.phase is PolicyPhase.RECOVER


def test_managed_checkpoint_keeps_previous_checkpoint_when_async_agent_state_is_ambiguous():
    runtime = SimpleNamespace(
        state=SimpleNamespace(step=7),
        event_log=SimpleNamespace(emit=Mock()),
        _require_checkpoint_recovery=Mock(),
        checkpoint_manager=object(),
        backend=None,
        agents=[],
    )
    worker = SimpleNamespace(checkpoint_safe=lambda: False)
    runtime._active_async_agent_worker = worker

    _RuntimeCore.save_checkpoint(runtime)

    runtime.event_log.emit.assert_called_once()
    assert runtime.event_log.emit.call_args.args[0] == "checkpoint_skipped"


def test_distributed_checkpoint_skips_when_any_rank_reports_unready():
    coordinate = Mock(side_effect=[True, False])
    runtime = SimpleNamespace(
        state=SimpleNamespace(step=8),
        event_log=SimpleNamespace(emit=Mock()),
        _require_checkpoint_recovery=Mock(),
        checkpoint_manager=object(),
        backend=SimpleNamespace(_distributed_active=lambda: True, coordinate_checkpoint_readiness=coordinate),
        agents=[],
        _active_async_agent_worker=SimpleNamespace(checkpoint_safe=lambda: False),
    )

    _RuntimeCore.save_checkpoint(runtime)

    assert coordinate.call_args_list == [call(True), call(False)]
    runtime.event_log.emit.assert_called_once()
    assert runtime.event_log.emit.call_args.args[0] == "checkpoint_skipped"
