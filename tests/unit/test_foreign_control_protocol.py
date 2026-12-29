"""Failure boundaries for foreign write-back and checkpoint publication."""
import json
import pickle
from types import SimpleNamespace

import pytest

from wetrain import Experiment, InterventionPolicy, KLDivergenceGuard, RecoveryAgent
from wetrain.governance.mutation_handler import MutationResult
from wetrain.integrations import ForeignTrainerAdapter
from wetrain.integrations._control_sync import PROTOCOL_VERSION, ControlStepSync
from wetrain.integrations.hf_trainer import HFTrainerWeTrainCallback


def make_adapter(tmp_path):
    experiment = (Experiment("foreign-protocol").artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=10)
        .interventions(InterventionPolicy.learning_rate(cooldown_steps=0))
        .agent(KLDivergenceGuard(max_kl=0.1, reduce_factor=0.5)))
    return ForeignTrainerAdapter(experiment.bridge(), optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]),
                                 distributed_sync=False)


def test_checkpoint_follows_successful_external_writeback(tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path)
    published = []
    monkeypatch.setattr(adapter.bridge, "save_checkpoint", lambda: published.append(adapter.optimizer.param_groups[0]["lr"]))
    adapter.report_step({"loss": 1.0, "kl_divergence": 0.5}, step=1)
    assert published == [0.05]


def test_shared_lr_control_scales_all_parameter_groups_across_optimizers(tmp_path):
    adapter = make_adapter(tmp_path)
    first = SimpleNamespace(param_groups=[{"lr": 0.1}, {"lr": 0.05}])
    second = SimpleNamespace(param_groups=[{"lr": 0.02}, {"lr": 0.01}])
    adapter.optimizer = (first, second)

    result = adapter.report_step({"loss": 1.0, "kl_divergence": 0.5}, step=1)

    assert result.last_mutation is not None
    assert result.last_mutation.action == "set_learning_rate"
    assert [group["lr"] for optimizer in (first, second) for group in optimizer.param_groups] == [
        0.05,
        0.025,
        0.01,
        0.005,
    ]
    capability = adapter.capabilities().for_action("adjust_learning_rate")
    assert capability.supported
    assert capability.target == "optimizers.param_groups"
    assert adapter.applied[-1].target == "optimizers"


def test_failed_hook_cannot_publish_checkpoint_or_retry_without_recovery(tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path)
    calls, published = [], []

    def reject(value):
        calls.append(value)
        raise OSError("native scheduler rejected write")

    adapter.register_writeback_hook("set_learning_rate", reject)
    monkeypatch.setattr(adapter.bridge, "save_checkpoint", lambda: published.append(True))
    with pytest.raises(RuntimeError, match="write-back failed"):
        adapter.report_step({"loss": 1.0, "kl_divergence": 0.5}, step=1)
    assert adapter.bridge.state.status == "failed"
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"]
    with pytest.raises(RuntimeError, match="recovery is required"):
        adapter.report_step({"loss": 1.0, "kl_divergence": 0.5}, step=2)
    assert published == []
    assert calls == [0.05]
    assert adapter.bridge.state.diagnostics["foreign_control_error"]["phase"] == "write-back"
    recovery_calls = []
    monkeypatch.setattr(adapter.bridge, "observe_error", lambda exc: recovery_calls.append(exc) or True)
    assert not adapter.observe_error(OSError("retry requested"))
    assert not recovery_calls
    assert adapter.finish(status="completed").state.status == "failed"
    assert published == []


def test_native_failure_cannot_be_recovered_from_a_control_sidecar_alone(tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path)
    adapter.bridge.agents.append(RecoveryAgent())
    assert adapter.bridge.checkpoint_manager is not None
    recovery_calls = []
    monkeypatch.setattr(adapter.bridge, "restore_latest_checkpoint", lambda: recovery_calls.append(True))

    assert not adapter.observe_error(RuntimeError("native optimizer update failed"))

    assert recovery_calls == []
    assert adapter.bridge.state.status == "failed"
    assert adapter.bridge.state.diagnostics["can_recover"] is False
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"] is True
    assert adapter.bridge.state.diagnostics["foreign_control_error"]["phase"] == "native-training"
    with pytest.raises(RuntimeError, match="recovery is required"):
        adapter.report_step({"loss": 1.0}, step=1)
    assert adapter.finish().state.status == "failed"


def test_late_foreign_error_keeps_a_terminal_run_terminal(tmp_path):
    adapter = make_adapter(tmp_path)
    adapter.report_step({"loss": 1.0}, step=1, run_agents=False, save_checkpoint=False)
    adapter.finish(status="goal_reached")

    assert not adapter.observe_error(RuntimeError("late callback failure"))

    assert adapter.bridge.state.status == "goal_reached"
    assert adapter.bridge.state.diagnostics["exception"] == "RuntimeError('late callback failure')"
    assert not adapter.bridge.state.diagnostics.get("mutation_recovery_required", False)


def test_native_training_session_defers_callback_finish_until_native_call_returns(tmp_path):
    adapter = make_adapter(tmp_path)

    with adapter.native_training_session():
        deferred = adapter.finish(status="goal_reached")
        assert not adapter.bridge._finished
        assert deferred.state is adapter.bridge.state

    assert adapter.bridge._finished
    assert adapter.bridge.state.status == "goal_reached"


def test_native_training_session_turns_native_exception_into_failed_run(tmp_path):
    adapter = make_adapter(tmp_path)

    with pytest.raises(RuntimeError, match="trainer failed after callback finish"):
        with adapter.native_training_session():
            adapter.finish(status="goal_reached")
            raise RuntimeError("trainer failed after callback finish")

    assert adapter.bridge._finished
    assert adapter.bridge.state.status == "failed"
    assert adapter.bridge.state.diagnostics["can_recover"] is False
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"] is True


def test_foreign_sidecar_restore_requires_exact_framework_step(tmp_path, monkeypatch):
    source = make_adapter(tmp_path)
    source.report_step({"loss": 1.0, "kl_divergence": 0.5}, step=1)
    saved = source.bridge.checkpoint_manager.load_step(1)
    assert saved is not None

    resumed = make_adapter(tmp_path)
    resumed.restore_checkpoint(step=1)
    resumed.restore_native_controls()
    assert resumed.bridge.state.step == 1
    assert resumed.bridge.intervention_tracker.counts == source.bridge.intervention_tracker.counts

    misaligned = make_adapter(tmp_path)
    misaligned.bridge.checkpoint_manager.path_for_step(2).write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(RuntimeError, match="state step does not match native checkpoint step 2"):
        misaligned.restore_checkpoint(step=2)
    assert misaligned.bridge.state.step == 0
    assert misaligned.bridge.state.diagnostics["mutation_recovery_required"]


def test_restored_sidecar_requires_native_control_replay_before_training(tmp_path):
    source = make_adapter(tmp_path)
    source.report_step({"loss": 1.0, "kl_divergence": 0.5}, step=1)

    resumed = make_adapter(tmp_path)
    resumed.restore_checkpoint(step=1)
    with pytest.raises(RuntimeError, match=r"restore_native_controls\(\)"):
        resumed.report_step({"loss": 0.8}, step=2)
    assert resumed.bridge.state.diagnostics["mutation_recovery_required"]


def test_hf_save_rejects_unobserved_checkpoint_step(tmp_path):
    adapter = make_adapter(tmp_path)
    callback = HFTrainerWeTrainCallback(adapter)
    with pytest.raises(RuntimeError, match="framework checkpoint is at step 1"):
        callback.on_save(None, SimpleNamespace(global_step=1), SimpleNamespace())
    assert adapter.bridge.checkpoint_manager.list_steps() == []
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"]


def test_hf_resume_fails_closed_when_sidecars_are_disabled(tmp_path):
    experiment = Experiment("hf-sidecar-disabled").artifacts(tmp_path)
    experiment.enable_checkpoints = False
    callback = HFTrainerWeTrainCallback(ForeignTrainerAdapter(experiment.bridge()))
    with pytest.raises(RuntimeError, match="sidecar checkpoints are disabled"):
        callback.on_train_begin(None, SimpleNamespace(global_step=1), SimpleNamespace())
    assert callback.adapter.bridge.state.diagnostics["mutation_recovery_required"]


@pytest.mark.parametrize("optimizer", [SimpleNamespace(), SimpleNamespace(param_groups=[])])
def test_invalid_bound_optimizer_cannot_claim_success(tmp_path, optimizer):
    adapter = make_adapter(tmp_path)
    adapter.optimizer = optimizer
    with pytest.raises(RuntimeError, match="non-empty param_groups"):
        adapter.report_step({"loss": 1.0, "kl_divergence": 0.5}, step=1)
    assert not adapter.applied


@pytest.mark.parametrize("action,attribute", [
    ("adjust_entropy_coefficient", "entropy_coeff"),
    ("adjust_kl_coefficient", "kl_coef"),
    ("adjust_max_grad_norm", "max_grad_norm"),
])
def test_native_argument_setter_failures_are_not_swallowed(tmp_path, action, attribute):
    adapter = make_adapter(tmp_path)
    adapter.safe_actions = (action,)
    adapter.trainer_args = type("ReadOnlyArgs", (), {attribute: property(lambda self: 0.1)})()
    result = adapter.bridge.observe_step(metrics={"loss": 1.0}, run_agents=False, save_checkpoint=False)
    result.mutations = [MutationResult(action, [], 0.2)]
    with pytest.raises(AttributeError):
        adapter.apply_safe_mutations(result)
    assert not adapter.applied


@pytest.mark.parametrize(
    "wire",
    [
        None,
        b"invalid pickle",
        pickle.dumps({"version": PROTOCOL_VERSION + 1, "sequence": 0, "payload": {}}),
        pickle.dumps({"version": PROTOCOL_VERSION, "sequence": 1, "payload": {}}),
    ],
)
def test_invalid_or_stale_control_messages_are_rejected(wire):
    class Dist:
        def get_rank(self):
            return 0
        def get_world_size(self):
            return 2
        def all_gather_object(self, reports, report):
            reports[:] = [report, report]
        def broadcast_object_list(self, payload, src):
            payload[0] = wire

    with pytest.raises((ValueError, pickle.UnpicklingError)):
        ControlStepSync(Dist(), sequence=0, step=1).broadcast(None)


def test_control_phase_mismatch_is_rejected():
    class Dist:
        def get_rank(self):
            return 0
        def get_world_size(self):
            return 2
        def all_gather_object(self, reports, report):
            reports[:] = [
                report,
                {"signature": (PROTOCOL_VERSION - 1, 0, 1, "native-control-read"), "error": None},
            ]
        def broadcast_object_list(self, payload, src):
            return None

    with pytest.raises(RuntimeError, match="rank 1: mismatched"):
        ControlStepSync(Dist(), sequence=0, step=1).run("native-control-read", lambda: None)


def test_distributed_detection_failure_cannot_fall_back_to_local_training(tmp_path, monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    adapter = make_adapter(tmp_path)
    adapter.distributed_sync = True
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    def broken_world_size():
        raise OSError("broken process group")

    monkeypatch.setattr(dist, "get_world_size", broken_world_size)
    with pytest.raises(RuntimeError, match="broken process group"):
        adapter.report_step({"loss": 1.0, "kl_divergence": 0.5}, step=1)
    assert adapter.bridge.state.status == "failed"
    assert adapter.optimizer.param_groups[0]["lr"] == 0.1


def test_failed_phase_agreement_is_not_reported_as_success():
    class Dist:
        def get_rank(self):
            return 0
        def get_world_size(self):
            return 2
        def all_gather_object(self, reports, report):
            raise OSError("communication unavailable")
        def broadcast_object_list(self, payload, src):
            return None

    with pytest.raises(RuntimeError, match="write-back agreement failed"):
        ControlStepSync(Dist(), sequence=0, step=1).run("write-back", lambda: None)
