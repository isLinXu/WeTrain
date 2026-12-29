"""Callback boundaries, safe writeback and training-gradient regressions."""
import pytest

pytest.importorskip("torch")

from types import SimpleNamespace as NS

import pytest

from wetrain import (
    AgentDecision,
    BaseAgent,
    ExecutionConfig,
    Experiment,
    FSDPConfig,
    GenericTrainingBridge,
    Goal,
    GradientCheckpointingConfig,
    Graph,
    GraphNode,
    InterventionPolicy,
    TorchExperiment,
)
from wetrain.integrations import ForeignTrainerAdapter, YOLOWeTrainCallbacks
from wetrain.integrations.hf_trainer import HFTrainerWeTrainCallback
from wetrain.ops.learning_rate import set_group_learning_rates


class Counter(BaseAgent):
    def __init__(self):
        self.calls = 0

    def decide(self, graph, state):
        self.calls += 1


def bridge(max_steps=10, agents=None):
    graph = Graph().add_node(GraphNode("optimizer", "optimizer", {"learning_rate": 0.1}))
    return GenericTrainingBridge("audit", graph, Goal(max_steps=max_steps), agents=agents or [])


def test_yolo_duplicate_epoch_updates_metrics_without_redeciding():
    counter = Counter()
    callback = YOLOWeTrainCallbacks(ForeignTrainerAdapter(bridge(agents=[counter])))
    trainer = NS(epoch=0, metrics={"loss": 1.0}, optimizer=NS(param_groups=[{"lr": 0.1}]), stop=False)
    callback.on_train_epoch_end(trainer)
    trainer.metrics["mAP50"] = 0.6
    callback.on_fit_epoch_end(trainer)
    assert callback.last_result.state.step == 1
    assert callback.last_result.state.metric("map50") == 0.6
    assert callback.last_result.state.diagnostics["boundary"] == "fit"
    assert callback.last_result.state.diagnostics["observation_kind"] == "training"
    assert counter.calls == 1
    assert not trainer.stop


def test_yolo_final_evaluation_does_not_advance_training_state():
    counter = Counter()
    callback = YOLOWeTrainCallbacks(ForeignTrainerAdapter(bridge(agents=[counter])))
    trainer = NS(epoch=0, metrics={"loss": 1.0}, optimizer=NS(param_groups=[{"lr": 0.1}]), stop=False)
    callback.on_train_epoch_start(trainer)
    callback.on_fit_epoch_end(trainer)
    assert callback.last_result.state.step == 1

    # Ultralytics final_eval increments epoch to keep best-model metrics out of the
    # last training row, then emits on_fit_epoch_end without starting an epoch.
    trainer.epoch = 1
    trainer.metrics = {"loss": 0.5}
    callback.on_fit_epoch_end(trainer)
    assert callback.last_result.state.step == 1
    assert callback.last_result.state.metric("loss") == 1.0
    assert counter.calls == 1


def test_yolo_validation_goal_is_recorded_as_evaluation():
    counter = Counter()
    experiment = (
        Experiment("yolo-validation-kind")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="map50", direction="max", max_steps=5)
        .agent(counter)
    )
    optimizer = NS(param_groups=[{"lr": 0.1}])
    callback = YOLOWeTrainCallbacks(ForeignTrainerAdapter(experiment.bridge(), optimizer=optimizer))
    trainer = NS(epoch=0, metrics={"metrics/mAP50(B)": 0.6}, optimizer=optimizer, stop=False)

    callback.on_train_epoch_start(trainer)
    callback.on_fit_epoch_end(trainer)

    assert callback.last_result is not None
    assert callback.last_result.state.step == 1
    assert callback.last_result.state.metric("map50") == pytest.approx(0.6)
    assert callback.last_result.state.diagnostics["boundary"] == "fit"
    assert callback.last_result.state.diagnostics["observation_kind"] == "evaluation"
    assert counter.calls == 1


def test_yolo_batch_end_does_not_count_accumulation_batches_as_control_steps():
    training_bridge = bridge()
    callback = YOLOWeTrainCallbacks(ForeignTrainerAdapter(training_bridge))
    trainer = NS(epoch=0, loss=1.0, optimizer=NS(param_groups=[{"lr": 0.1}]), stop=False, stop_training=False)

    for _ in range(4):
        callback.on_train_batch_end(trainer)

    assert callback.last_result is None
    assert training_bridge.state.step == 0


def test_yolo_batch_end_propagates_existing_stop():
    callback = YOLOWeTrainCallbacks(ForeignTrainerAdapter(bridge(max_steps=1)))
    trainer = NS(epoch=0, metrics={"loss": 1.0}, optimizer=NS(param_groups=[{"lr": 0.1}]), stop=False, stop_training=False)
    callback.on_train_epoch_start(trainer)
    callback.on_fit_epoch_end(trainer)
    assert callback.last_result.should_stop

    trainer.stop = False
    trainer.stop_training = False
    callback.on_train_batch_end(trainer)

    assert callback.last_result.should_stop
    assert trainer.stop and trainer.stop_training


def test_hf_eval_and_duplicate_logs_do_not_redecide_on_stale_loss():
    counter = Counter()
    callback = HFTrainerWeTrainCallback(ForeignTrainerAdapter(bridge(agents=[counter])))
    state, control = NS(global_step=1, epoch=0), NS(should_training_stop=False)
    callback.on_log(None, state, control, {"loss": 1.0})
    callback.on_log(None, state, control, {"eval_loss": 2.0})
    callback.on_log(None, state, control, {"loss": 1.0})
    state.global_step = 2
    callback.on_log(None, state, control, {"eval_loss": 3.0})
    assert counter.calls == 1
    callback.on_log(None, state, control, {"loss": 0.8})
    assert counter.calls == 2
    assert callback.last_result.state.metric("eval_loss") == 3.0


def test_hf_validation_metric_reconciles_sparse_steps_and_writes_lr_once(tmp_path):
    class ValidationLR(BaseAgent):
        def __init__(self):
            self.calls = 0

        def decide(self, graph, state):
            self.calls += 1
            if state.step == 2 and state.metric("eval_loss") is not None:
                return AgentDecision(
                    "adjust_learning_rate",
                    "apply a governed validation-driven learning-rate update",
                    {"learning_rate": 0.05},
                )

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    agent = ValidationLR()
    experiment = (
        Experiment("hf-validation")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="eval_loss", direction="min", max_steps=5)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0, min_lr=1e-3, max_lr=0.2)
        )
        .agent(agent)
    )
    optimizer = NS(param_groups=[{"lr": 0.1}])
    callback = HFTrainerWeTrainCallback(
        ForeignTrainerAdapter(experiment.bridge(), optimizer=optimizer),
        log_every=10,
    )
    state, control = NS(global_step=2, epoch=1.0), NS(
        should_training_stop=False, should_epoch_stop=False
    )

    # HF may deliver the evaluation through on_log first, with scalar metadata
    # such as epoch alongside the eval_* metrics.
    callback.on_log(None, state, control, {"eval_loss": 0.4, "eval_runtime": 0.2, "epoch": 1.0})
    assert callback.adapter.bridge.state.step == 2
    assert callback.adapter.bridge.state.diagnostics["native_step_gap"] == 2
    assert callback.adapter.bridge.state.diagnostics["observation_kind"] == "evaluation"
    assert callback.adapter.bridge.state.metric("eval_loss") == pytest.approx(0.4)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert agent.calls == 1

    # Trainer then emits on_evaluate with the same metrics. The decision and
    # timeline update must not be duplicated.
    callback.on_evaluate(None, state, control, {"eval_loss": 0.4, "eval_runtime": 0.2})
    assert callback.adapter.bridge.state.step == 2
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert agent.calls == 1


def test_hf_evaluation_goal_propagates_cooperative_stop():
    counter = Counter()
    experiment = (
        Experiment("hf-validation-stop")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="eval_loss", direction="min", target=1.0, max_steps=10)
        .agent(counter)
    )
    callback = HFTrainerWeTrainCallback(ForeignTrainerAdapter(experiment.bridge()))
    state = NS(global_step=2, epoch=1.0)
    control = NS(should_training_stop=False, should_epoch_stop=False)

    callback.on_evaluate(None, state, control, {"eval_loss": 0.5})

    assert callback.last_result is not None and callback.last_result.goal_reached
    assert control.should_training_stop
    assert control.should_epoch_stop
    assert counter.calls == 1


def test_hf_save_reconciles_sparse_native_step_before_sidecar_publish(tmp_path):
    experiment = (
        Experiment("hf-save-reconcile")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=10)
    )
    callback = HFTrainerWeTrainCallback(ForeignTrainerAdapter(experiment.bridge()))
    state = NS(global_step=3, epoch=1.0)
    control = NS(should_training_stop=False, should_epoch_stop=False, should_save=True)

    callback.on_step_end(None, state, control)
    callback.on_save(None, state, control)

    assert callback.adapter.bridge.state.step == 3
    assert callback.adapter.bridge.state.diagnostics["hf_callback_phase"] == "step_reconciliation"
    assert callback.adapter.bridge.checkpoint_manager.load_step(3) is not None
    assert not control.should_training_stop


def test_hf_step_end_does_not_emit_per_update_bridge_events():
    callback = HFTrainerWeTrainCallback(ForeignTrainerAdapter(bridge(max_steps=10)))
    state = NS(global_step=1, epoch=0.5)
    control = NS(should_training_stop=False, should_epoch_stop=False, should_save=False)

    callback.on_step_end(None, state, control)

    assert callback.adapter.bridge.state.step == 0


def test_learning_rate_preserves_group_ratios_and_rejects_undefined_anchor():
    groups = [{"lr": 0.1}, {"lr": 0.01}]
    set_group_learning_rates(groups, 0.05)
    assert [item["lr"] for item in groups] == pytest.approx([0.05, 0.005])
    groups = [{"lr": 0.0}, {"lr": 0.01}]
    with pytest.raises(ValueError):
        set_group_learning_rates(groups, 0.05)
    assert groups == [{"lr": 0.0}, {"lr": 0.01}]


def test_learning_rate_tensor_writeback_preserves_tensor_identity_and_group_ratios():
    torch = pytest.importorskip("torch")
    first_lr = torch.tensor(0.1)
    second_lr = torch.tensor(0.02)
    groups = [{"lr": first_lr}, {"lr": second_lr}]

    set_group_learning_rates(groups, 0.05)

    assert groups[0]["lr"] is first_lr
    assert groups[1]["lr"] is second_lr
    torch.testing.assert_close(first_lr, torch.tensor(0.05))
    torch.testing.assert_close(second_lr, torch.tensor(0.01))


def test_learning_rate_writeback_rolls_back_only_groups_already_changed():
    class RejectTargetLR(dict):
        def __setitem__(self, key, value):
            if key == "lr" and value == pytest.approx(0.005):
                raise RuntimeError("native optimizer rejected the LR")
            super().__setitem__(key, value)

    groups = [{"lr": 0.1}, RejectTargetLR(lr=0.01)]

    with pytest.raises(RuntimeError, match="native optimizer rejected"):
        set_group_learning_rates(groups, 0.05)

    assert groups[0]["lr"] == pytest.approx(0.1)
    assert groups[1]["lr"] == pytest.approx(0.01)


def test_writeback_requires_explicit_non_lr_contract():
    from wetrain.governance.mutation_handler import MutationResult
    adapter = ForeignTrainerAdapter(bridge(), trainer_args=NS(entropy_coeff=0.01))
    result = adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)
    result.mutations = [MutationResult("adjust_entropy_coefficient", [], 0.2)]
    assert not adapter.apply_safe_mutations(result)
    assert adapter.trainer_args.entropy_coeff == 0.01
    received = []
    adapter.register_writeback_hook("adjust_entropy_coefficient", received.append)
    adapter.apply_safe_mutations(result)
    assert adapter.trainer_args.entropy_coeff == 0.2
    assert received == [0.2]


def test_add_writeback_hook_composes_and_reports_compound_target():
    optimizer = NS(param_groups=[{"lr": 0.1}])
    adapter = ForeignTrainerAdapter(bridge(), optimizer=optimizer)
    received = []
    adapter.register_writeback_hook("adjust_learning_rate", lambda value: received.append(("first", value)))
    adapter.add_writeback_hook("set_learning_rate", lambda value: received.append(("second", value)))

    adapter.writeback_hooks["adjust_learning_rate"](0.05)

    assert received == [("first", 0.05), ("second", 0.05)]
    capability = adapter.capabilities().for_action("set_learning_rate")
    assert capability.target == "optimizer.param_groups+writeback_hook"


def test_yolo_unsupported_scheduler_fails_closed_before_checkpoint(tmp_path):
    class SetLR(BaseAgent):
        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision("adjust_learning_rate", "test unsupported scheduler", {"learning_rate": 0.05})

        def apply(self, graph, mutations, decision):
            mutations.set_learning_rate(decision.payload["learning_rate"])

    experiment = (
        Experiment("yolo-unsupported-scheduler")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0, min_lr=1e-5, max_lr=0.2))
        .agent(SetLR())
    )
    optimizer = NS(param_groups=[{"lr": 0.1}])
    callback = YOLOWeTrainCallbacks(ForeignTrainerAdapter(experiment.bridge(), optimizer=optimizer))
    trainer = NS(
        epoch=0,
        metrics={"loss": 1.0},
        optimizer=optimizer,
        scheduler=NS(base_lrs=[], lr_lambdas=[], last_epoch=0),
        stop=False,
    )
    callback.on_train_start(trainer)
    callback.on_train_epoch_start(trainer)

    with pytest.raises(RuntimeError, match="Foreign write-back failed"):
        callback.on_fit_epoch_end(trainer)

    assert callback.adapter.bridge.state.diagnostics["mutation_recovery_required"]
    assert callback.adapter.bridge.state.diagnostics["foreign_writeback_error"]


def test_broadcast_failure_fails_closed(monkeypatch):
    adapter = ForeignTrainerAdapter(bridge())
    class BrokenCollective:
        rank = 1
        world_size = 2

        def all_gather_object(self, report):
            return [dict(report, rank=rank) for rank in range(self.world_size)]

        def broadcast_object(self, value, *, src=0):
            raise OSError("connection closed")

    monkeypatch.setattr(adapter, "_dist_info", lambda: (True, 1, BrokenCollective()))
    with pytest.raises(RuntimeError, match="broadcast failed"):
        adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)
    assert adapter.bridge.state.status == "failed"


@pytest.mark.parametrize("use_amp", [False, True])
def test_auxiliary_loss_changes_real_training_gradient(use_amp):
    torch = pytest.importorskip("torch")
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[1.0]]))
        def forward(self, x):
            if torch.is_autocast_enabled("cpu"):
                raise RuntimeError("test model requires full precision")
            return x @ self.weight
        def auxiliary_losses(self):
            return {"penalty": 10 * self.weight.square().sum()}
    model = Model()
    experiment = TorchExperiment("aux").torch(
        model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        dataloader=DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1)), batch_size=2),
        loss_fn=nn.MSELoss(), use_amp=use_amp,
        auxiliary_loss_weights={"penalty": 0.5}, auxiliary_loss_default_weight=0.1,
    )
    output = experiment.torch_adapter.step(None)
    assert output["metrics"]["loss"] == pytest.approx(6.0)
    assert output["diagnostics"]["auxiliary_losses"]["penalty"] == pytest.approx(5.0)
    assert model.weight.item() == pytest.approx(-0.2)
    assert not output["diagnostics"]["amp_enabled"]


@pytest.mark.parametrize("use_rng", [True, False])
def test_checkpointed_first_layer_backpropagates_with_plain_inputs(use_rng):
    torch = pytest.importorskip("torch")
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter
    model = nn.Sequential(nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        model[0].weight.fill_(1.0)
    adapter = TorchRuntimeAdapter(TorchComponents(
        model, torch.optim.SGD(model.parameters(), lr=0.1),
        DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1)), batch_size=2), nn.MSELoss(),
        execution=ExecutionConfig(gradient_checkpointing=GradientCheckpointingConfig(enabled=True, use_rng=use_rng)),
    ))
    assert adapter._gc_enabled
    adapter.step(None)
    assert model[0].weight.item() == pytest.approx(0.8)


def test_fsdp_size_policy_obeys_parameter_threshold(monkeypatch):
    pytest.importorskip("torch")
    import torch.distributed.fsdp as fsdp
    from torch import nn

    from wetrain.torch.torch_distributed import TorchDistributedMixin
    captured = {}
    def fake_fsdp(model, **kwargs):
        captured.update(kwargs)
        return model
    monkeypatch.setattr(fsdp, "FullyShardedDataParallel", fake_fsdp)
    runtime = NS(execution=ExecutionConfig(fsdp_config=FSDPConfig(wrap_min_num_params=10)), components=NS(model=nn.Linear(1, 1)))
    TorchDistributedMixin._wrap_fsdp(runtime)
    policy = captured["auto_wrap_policy"]
    assert policy(nn.Linear(1, 1), recurse=True, nonwrapped_numel=20)
    assert not policy(nn.Linear(1, 1), recurse=True, nonwrapped_numel=2)
