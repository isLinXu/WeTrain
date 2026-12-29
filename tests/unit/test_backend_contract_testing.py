from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from wetrain import ActionCapability, BackendCapabilities, UnsupportedActionError
from wetrain.testing import (
    BackendRecoveryEvidence,
    BackendStopEvidence,
    BackendTrainingEvidence,
    assert_backend_recovery_contract,
    assert_backend_stop_contract,
    assert_backend_update_contract,
)

_MISSING = object()


def profile() -> BackendCapabilities:
    return BackendCapabilities(
        "toy-foreign-backend",
        (
            ActionCapability(
                "set_learning_rate",
                True,
                "native.optimizer.lr",
                verification="declared",
                write_point="before_the_next_native_update",
            ),
        ),
        observed_fields=("metrics.loss", "optimization.learning_rate"),
        stop_contract="caller must stop the native loop when should_stop is true",
        recovery_contract="restore the native checkpoint and matching WeTrain sidecar",
    )


def stop_profile(*, supports_stop=True) -> BackendCapabilities:
    return BackendCapabilities(
        "toy-foreign-backend",
        (
            ActionCapability(
                "stop_training",
                supports_stop,
                "BridgeStepResult.should_stop" if supports_stop else "none",
                reason="stop propagation is not implemented" if not supports_stop else "",
                verification="cooperative",
            ),
        ),
        observed_fields=("metrics.loss",),
        stop_contract="caller propagates should_stop into the native loop",
        recovery_contract="restore the native checkpoint and matching WeTrain sidecar",
    )


def recovery_profile(*, checkpoint_owner="framework") -> BackendCapabilities:
    return BackendCapabilities(
        "toy-foreign-backend",
        (),
        checkpoint_owner=checkpoint_owner,
        observed_fields=("metrics.loss",),
        stop_contract="caller propagates should_stop into the native loop",
        recovery_contract="restore the native framework checkpoint and matching WeTrain sidecar",
    )


def evidence(weight, momentum, losses, lrs, *, updates=2):
    return BackendTrainingEvidence(
        model_state={"weight": weight},
        optimizer_state={"momentum": momentum},
        trajectory=losses,
        updates=updates,
        controls={"set_learning_rate": lrs},
    )


def stop_evidence(*, weight=0.4, updates=3, signals=(3,)):
    return BackendStopEvidence(
        evidence(weight, 0.2, [1.0, 0.9, 0.8], [0.1, 0.1, 0.1], updates=updates),
        stop_signal_steps=signals,
    )


def recovery_evidence(
    *,
    weight=0.6,
    updates=4,
    agent_state=_MISSING,
    governance_state=_MISSING,
    resumed_from_step=None,
    native_checkpoint_loaded=False,
    wetrain_sidecar_loaded=False,
):
    return BackendRecoveryEvidence(
        evidence(weight, 0.1, [1.0, 0.7, 0.6, 0.5], [0.1, 0.02, 0.02, 0.02], updates=updates),
        agent_state={"done": True} if agent_state is _MISSING else agent_state,
        governance_state=(
            {"counts": {"adjust_learning_rate": 1}}
            if governance_state is _MISSING
            else governance_state
        ),
        resumed_from_step=resumed_from_step,
        native_checkpoint_loaded=native_checkpoint_loaded,
        wetrain_sidecar_loaded=wetrain_sidecar_loaded,
    )


def cases(*, observed=None, controlled=None, reference=None):
    return {
        "native_baseline": lambda: evidence(0.4, 0.2, [1.0, 0.8], [0.1, 0.1]),
        "observe_only": lambda: deepcopy(observed or evidence(0.4, 0.2, [1.0, 0.8], [0.1, 0.1])),
        "native_reference": lambda: deepcopy(reference or evidence(0.6, 0.1, [1.0, 0.7], [0.1, 0.02])),
        "agent_controlled": lambda: deepcopy(controlled or evidence(0.6, 0.1, [1.0, 0.7], [0.1, 0.02])),
    }


def run_contract(profile_value, run_cases):
    assert_backend_update_contract(
        profile_value,
        action="adjust_learning_rate",
        expected_control=[0.1, 0.02],
        values_equal=lambda left, right: left == right,
        **run_cases,
    )


def test_backend_update_contract_accepts_native_equivalent_runs():
    run_contract(profile(), cases())


def test_backend_update_contract_requires_complete_profile_before_training_runs():
    incomplete = BackendCapabilities(
        "incomplete",
        (ActionCapability("adjust_learning_rate", True, "native.lr", write_point="before_update"),),
    )
    called = []

    def scenario():
        called.append(True)

    with pytest.raises(ValueError, match="Incomplete backend contract"):
        assert_backend_update_contract(
            incomplete,
            action="adjust_learning_rate",
            expected_control=[0.1, 0.02],
            native_baseline=scenario,
            observe_only=scenario,
            native_reference=scenario,
            agent_controlled=scenario,
            values_equal=lambda left, right: left == right,
        )
    assert not called


def test_backend_update_contract_rejects_undeclared_action_before_training_runs():
    capabilities = BackendCapabilities(
        "read-only-backend",
        (),
        observed_fields=("metrics.loss",),
        stop_contract="caller handles should_stop",
        recovery_contract="framework checkpoint remains authoritative",
    )
    called = []

    def scenario():
        called.append(True)

    with pytest.raises(UnsupportedActionError, match="cannot execute adjust_learning_rate"):
        assert_backend_update_contract(
            capabilities,
            action="adjust_learning_rate",
            expected_control=[0.1, 0.02],
            native_baseline=scenario,
            observe_only=scenario,
            native_reference=scenario,
            agent_controlled=scenario,
            values_equal=lambda left, right: left == right,
        )
    assert not called


def test_backend_update_contract_detects_observe_only_drift():
    run_cases = cases(observed=evidence(0.41, 0.2, [1.0, 0.8], [0.1, 0.1]))

    with pytest.raises(AssertionError, match="native baseline vs observe-only model_state differs"):
        run_contract(profile(), run_cases)


def test_backend_update_contract_detects_agent_writeback_not_used_by_training():
    run_cases = cases(controlled=evidence(0.4, 0.2, [1.0, 0.8], [0.1, 0.1]))

    with pytest.raises(AssertionError, match="native reference vs Agent-controlled model_state differs"):
        run_contract(profile(), run_cases)


def test_backend_update_contract_compares_consumed_control_trajectory():
    run_cases = cases(controlled=evidence(0.6, 0.1, [1.0, 0.7], [0.1, 0.1]))

    with pytest.raises(AssertionError, match="native reference vs Agent-controlled controls differs"):
        run_contract(profile(), run_cases)


def test_backend_update_contract_rejects_workload_insensitive_native_control():
    unchanged_training = evidence(0.4, 0.2, [1.0, 0.8], [0.1, 0.02])
    run_cases = cases(reference=unchanged_training, controlled=unchanged_training)

    with pytest.raises(AssertionError, match="did not change training evidence from native_baseline"):
        run_contract(profile(), run_cases)


def test_backend_update_contract_requires_actual_native_updates():
    run_cases = cases(observed=evidence(0.4, 0.2, [1.0, 0.8], [0.1, 0.1], updates=0))

    with pytest.raises(AssertionError, match="observe_only completed no native training updates"):
        run_contract(profile(), run_cases)


def test_backend_stop_contract_accepts_equivalent_exact_boundary_stop():
    assert_backend_stop_contract(
        stop_profile(),
        expected_stop_step=3,
        native_reference=lambda: stop_evidence(),
        agent_controlled=lambda: stop_evidence(),
        values_equal=lambda left, right: left == right,
    )


def test_backend_stop_contract_requires_declared_stop_before_running_scenarios():
    called = []

    def scenario():
        called.append(True)

    with pytest.raises(UnsupportedActionError, match="cannot execute stop_training"):
        assert_backend_stop_contract(
            stop_profile(supports_stop=False),
            expected_stop_step=3,
            native_reference=scenario,
            agent_controlled=scenario,
            values_equal=lambda left, right: left == right,
        )
    assert not called


def test_backend_stop_contract_detects_signal_before_expected_step():
    with pytest.raises(AssertionError, match="agent_controlled stop signals differ"):
        assert_backend_stop_contract(
            stop_profile(),
            expected_stop_step=3,
            native_reference=lambda: stop_evidence(),
            agent_controlled=lambda: stop_evidence(updates=2, signals=(2,)),
            values_equal=lambda left, right: left == right,
        )


def test_backend_stop_contract_detects_native_loop_overrun():
    with pytest.raises(AssertionError, match="completed 4 native updates; expected exactly 3"):
        assert_backend_stop_contract(
            stop_profile(),
            expected_stop_step=3,
            native_reference=lambda: stop_evidence(),
            agent_controlled=lambda: stop_evidence(updates=4),
            values_equal=lambda left, right: left == right,
        )


def test_backend_stop_contract_compares_native_training_outcome():
    with pytest.raises(AssertionError, match="native reference vs Agent-controlled model_state differs"):
        assert_backend_stop_contract(
            stop_profile(),
            expected_stop_step=3,
            native_reference=lambda: stop_evidence(),
            agent_controlled=lambda: stop_evidence(weight=0.5),
            values_equal=lambda left, right: left == right,
        )


def test_backend_stop_contract_requires_positive_one_based_step():
    with pytest.raises(ValueError, match="expected_stop_step must be a positive"):
        assert_backend_stop_contract(
            stop_profile(),
            expected_stop_step=0,
            native_reference=lambda: stop_evidence(),
            agent_controlled=lambda: stop_evidence(),
            values_equal=lambda left, right: left == right,
        )


def test_backend_recovery_contract_accepts_matching_native_and_sidecar_resume():
    assert_backend_recovery_contract(
        recovery_profile(),
        resumed_from_step=2,
        final_step=4,
        uninterrupted=lambda: recovery_evidence(),
        interrupted_resumed=lambda: recovery_evidence(
            resumed_from_step=2,
            native_checkpoint_loaded=True,
            wetrain_sidecar_loaded=True,
        ),
        values_equal=lambda left, right: left == right,
    )


def test_backend_recovery_contract_rejects_missing_agent_and_governance_evidence():
    with pytest.raises(AssertionError, match="uninterrupted did not report Agent state evidence"):
        assert_backend_recovery_contract(
            recovery_profile(),
            resumed_from_step=2,
            final_step=4,
            uninterrupted=lambda: recovery_evidence(agent_state=None, governance_state=None),
            interrupted_resumed=lambda: recovery_evidence(
                agent_state=None,
                governance_state=None,
                resumed_from_step=2,
                native_checkpoint_loaded=True,
                wetrain_sidecar_loaded=True,
            ),
            values_equal=lambda left, right: left == right,
        )


@pytest.mark.parametrize(
    ("scenario", "field", "message"),
    [
        ("interrupted_resumed", "agent_state", "interrupted_resumed did not report Agent state evidence"),
        (
            "uninterrupted",
            "governance_state",
            "uninterrupted did not report governance state evidence",
        ),
    ],
)
def test_backend_recovery_contract_requires_evidence_in_both_scenarios(scenario, field, message):
    reference = recovery_evidence()
    resumed = recovery_evidence(
        resumed_from_step=2,
        native_checkpoint_loaded=True,
        wetrain_sidecar_loaded=True,
    )
    if scenario == "uninterrupted":
        reference = replace(reference, **{field: None})
    else:
        resumed = replace(resumed, **{field: None})

    with pytest.raises(AssertionError, match=message):
        assert_backend_recovery_contract(
            recovery_profile(),
            resumed_from_step=2,
            final_step=4,
            uninterrupted=lambda: reference,
            interrupted_resumed=lambda: resumed,
            values_equal=lambda left, right: left == right,
        )


def test_backend_recovery_contract_requires_framework_owned_checkpoint_before_runs():
    called = []

    def scenario():
        called.append(True)

    with pytest.raises(ValueError, match="framework-owned native checkpoint"):
        assert_backend_recovery_contract(
            recovery_profile(checkpoint_owner="wetrain"),
            resumed_from_step=2,
            final_step=4,
            uninterrupted=scenario,
            interrupted_resumed=scenario,
            values_equal=lambda left, right: left == right,
        )
    assert not called


def test_backend_recovery_contract_rejects_missing_checkpoint_pair():
    with pytest.raises(AssertionError, match="did not load the framework-native checkpoint"):
        assert_backend_recovery_contract(
            recovery_profile(),
            resumed_from_step=2,
            final_step=4,
            uninterrupted=lambda: recovery_evidence(),
            interrupted_resumed=lambda: recovery_evidence(resumed_from_step=2),
            values_equal=lambda left, right: left == right,
        )


def test_backend_recovery_contract_requires_matching_wetrain_sidecar():
    with pytest.raises(AssertionError, match="did not load the matching WeTrain sidecar"):
        assert_backend_recovery_contract(
            recovery_profile(),
            resumed_from_step=2,
            final_step=4,
            uninterrupted=lambda: recovery_evidence(),
            interrupted_resumed=lambda: recovery_evidence(
                resumed_from_step=2,
                native_checkpoint_loaded=True,
            ),
            values_equal=lambda left, right: left == right,
        )


def test_backend_recovery_contract_rejects_wrong_resume_step():
    with pytest.raises(AssertionError, match="resumed from step 1; expected 2"):
        assert_backend_recovery_contract(
            recovery_profile(),
            resumed_from_step=2,
            final_step=4,
            uninterrupted=lambda: recovery_evidence(),
            interrupted_resumed=lambda: recovery_evidence(
                resumed_from_step=1,
                native_checkpoint_loaded=True,
                wetrain_sidecar_loaded=True,
            ),
            values_equal=lambda left, right: left == right,
        )


def test_backend_recovery_contract_compares_agent_governance_and_training_state():
    with pytest.raises(AssertionError, match="Agent state differs"):
        assert_backend_recovery_contract(
            recovery_profile(),
            resumed_from_step=2,
            final_step=4,
            uninterrupted=lambda: recovery_evidence(),
            interrupted_resumed=lambda: recovery_evidence(
                agent_state={"done": False},
                resumed_from_step=2,
                native_checkpoint_loaded=True,
                wetrain_sidecar_loaded=True,
            ),
            values_equal=lambda left, right: left == right,
        )


def test_backend_recovery_contract_compares_governance_state():
    with pytest.raises(AssertionError, match="governance state differs"):
        assert_backend_recovery_contract(
            recovery_profile(),
            resumed_from_step=2,
            final_step=4,
            uninterrupted=lambda: recovery_evidence(),
            interrupted_resumed=lambda: recovery_evidence(
                governance_state={"counts": {"adjust_learning_rate": 0}},
                resumed_from_step=2,
                native_checkpoint_loaded=True,
                wetrain_sidecar_loaded=True,
            ),
            values_equal=lambda left, right: left == right,
        )


def test_backend_recovery_contract_rejects_training_overrun():
    with pytest.raises(AssertionError, match="interrupted_resumed completed 5 native updates; expected 4"):
        assert_backend_recovery_contract(
            recovery_profile(),
            resumed_from_step=2,
            final_step=4,
            uninterrupted=lambda: recovery_evidence(),
            interrupted_resumed=lambda: recovery_evidence(
                updates=5,
                resumed_from_step=2,
                native_checkpoint_loaded=True,
                wetrain_sidecar_loaded=True,
            ),
            values_equal=lambda left, right: left == right,
        )


def test_backend_recovery_contract_requires_resume_before_final_step():
    with pytest.raises(ValueError, match="final_step must be greater than resumed_from_step"):
        assert_backend_recovery_contract(
            recovery_profile(),
            resumed_from_step=4,
            final_step=4,
            uninterrupted=lambda: recovery_evidence(),
            interrupted_resumed=lambda: recovery_evidence(),
            values_equal=lambda left, right: left == right,
        )
