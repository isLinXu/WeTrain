"""Foreign trainer adapter regressions (observe + LR sync + callbacks)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from wetrain import (
    AdaptiveLRAgent,
    AgentDecision,
    BaseAgent,
    EntropyCollapseAgent,
    Experiment,
    GraphEdge,
    GraphNode,
    InterventionPolicy,
    WarmupLRAgent,
)
from wetrain.integrations import (
    ForeignTrainerAdapter,
    ForeignTrialConfig,
    LLaMAFactoryWeTrainCallback,
    PyTorchLoopAdapter,
    YOLOWeTrainCallbacks,
    attach_yolo_callbacks,
    build_llamafactory_callback,
    run_foreign_autotrain,
)
from wetrain.orchestration.composite import ChainedAgent, CompositeAgent


def test_foreign_adapter_reports_and_syncs_lr(tmp_path) -> None:
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    exp = (
        Experiment("foreign-lr")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=1e-9, max_steps=5)
        .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=1, min_lr=1e-5, max_lr=0.2))
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
    )
    adapter = exp.foreign_adapter(optimizer=optimizer)

    # Flat loss to encourage AdaptiveLR to reduce LR.
    for step in range(1, 6):
        result = adapter.report_step({"loss": 1.0}, step=step, learning_rate=optimizer.param_groups[0]["lr"])
        assert result.state.step == step
        if result.should_stop:
            break

    final = adapter.finish()
    assert final.state.step >= 1
    # Graph / optimizer should stay in sync after any LR mutation.
    graph_lr = float(adapter.bridge.graph.get("optimizer").config["learning_rate"])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(graph_lr)


def test_experiment_foreign_adapter_forwards_distributed_metric_reducer(tmp_path) -> None:
    def reducer(rank_metrics):
        return rank_metrics[0]

    adapter = (
        Experiment("foreign-metric-reducer")
        .artifacts(tmp_path)
        .goal(primary_metric="loss", direction="min", max_steps=1)
        .foreign_adapter(
            distributed_metric_reducer=reducer,
            distributed_metric_reducer_id="test.identity-v1",
        )
    )

    assert adapter.distributed_metric_reducer is reducer
    assert adapter.distributed_metric_reducer_id == "test.identity-v1"
    adapter.finish()


@pytest.mark.parametrize("mutation_route", ["decide_graph", "apply_graph", "provider_graph"])
def test_foreign_agent_cannot_bypass_lr_governance_through_graph(tmp_path, mutation_route) -> None:
    class GraphMutatingAgent(BaseAgent):
        name = f"graph-mutator-{mutation_route}"

        def decide(self, graph, state):
            if mutation_route == "decide_graph":
                graph.mutate_node("optimizer", learning_rate=0.99)
            return AgentDecision("record_report", "attempt graph-only learning-rate write")

        def apply(self, graph, mutations, decision):
            if mutation_route == "apply_graph":
                graph.mutate_node("optimizer", learning_rate=0.99)
            elif mutation_route == "provider_graph":
                mutations.graph.mutate_node("optimizer", learning_rate=0.99)

    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    adapter = (
        Experiment(f"foreign-graph-mutation-{mutation_route}")
        .artifacts(tmp_path / mutation_route)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=5)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=1, cooldown_steps=0, min_lr=0.01, max_lr=0.2
            )
        )
        .agent(GraphMutatingAgent())
        .foreign_adapter(optimizer=optimizer)
    )

    adapter.report_step({"loss": 1.0}, step=1, learning_rate=optimizer.param_groups[0]["lr"])

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    assert adapter.bridge.graph.get("optimizer").config["learning_rate"] == pytest.approx(0.1)
    assert adapter.bridge.intervention_tracker.counts == {"record_report": 1}
    assert not any(item.action == "adjust_learning_rate" for item in adapter.applied)
    adapter.finish()


def test_foreign_adapter_observes_without_optimizer_node(tmp_path) -> None:
    adapter = (
        Experiment("foreign-observation-only")
        .artifacts(tmp_path)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .foreign_adapter()
    )

    result = adapter.report_step({"loss": 1.0}, step=1)

    assert result.state.step == 1
    assert result.state.learning_rate is None
    assert not adapter.capabilities().for_action("adjust_learning_rate").supported


def test_native_optimizer_without_graph_node_observes_until_governed_update(tmp_path) -> None:
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}, {"lr": 0.01}])
    adapter = (
        Experiment("native-optimizer-only")
        .artifacts(tmp_path)
        .goal(max_steps=4)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0, min_lr=1e-5, max_lr=0.2))
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
        .foreign_adapter(optimizer=optimizer)
    )

    first = adapter.report_step({"loss": 1.0}, step=1, learning_rate=0.1)
    assert first.state.learning_rate == pytest.approx(0.1)
    assert not adapter.applied
    assert "optimizer" not in adapter.bridge.graph.nodes
    assert [group["lr"] for group in optimizer.param_groups] == [0.1, 0.01]

    adapter.report_step({"loss": 1.0}, step=2, learning_rate=0.1)
    assert adapter.bridge.graph.get("optimizer").config["learning_rate"] == pytest.approx(0.05)
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([0.05, 0.005])
    adapter.finish()


def test_foreign_adapter_records_declared_work_units(tmp_path) -> None:
    adapter = (
        Experiment("foreign-work-units")
        .artifacts(tmp_path)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .foreign_adapter()
    )

    result = adapter.report_step(
        {"loss": 1.0},
        step=1,
        data={"work_units": 512, "work_unit_name": "tokens"},
        run_agents=False,
    )

    assert result.state.data["work_units"] == 512
    assert result.state.data["work_unit_name"] == "tokens"
    assert result.state.data["work_unit_scope"] == "global"
    assert result.state.history["data.work_units"] == [(1, 512.0)]
    assert result.state.categorical_history["data.work_unit_name"] == [(1, "tokens")]

    second = adapter.report_step({"loss": 0.9}, step=2, run_agents=False)
    assert "work_units" not in second.state.data
    assert "work_unit_name" not in second.state.data
    assert "work_unit_scope" not in second.state.data
    assert second.state.history["data.work_units"] == [(1, 512.0)]
    adapter.finish()


def test_foreign_adapter_normalizes_single_rank_work_unit_scope(tmp_path) -> None:
    experiment = (
        Experiment("rank-local-work-unit-single-rank")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.01)
        .goal(primary_metric="loss", direction="min", max_steps=1)
    )
    adapter = experiment.foreign_adapter()

    result = adapter.report_step(
        {"loss": 1.0},
        step=1,
        save_checkpoint=False,
        data={"work_units": 7, "work_unit_name": "samples", "work_unit_scope": "rank_local"},
    )

    assert result.state.data["work_units"] == 7.0
    assert result.state.data["work_unit_scope"] == "global"


def test_foreign_evaluation_observes_without_advancing_native_step(tmp_path) -> None:
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    adapter = (
        Experiment("foreign-evaluation")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="val_loss", direction="min", max_steps=5)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=1e-6, max_lr=1.0))
        .agent(WarmupLRAgent(warmup_steps=1, target_lr=0.05))
        .foreign_adapter(optimizer=optimizer)
    )

    adapter.report_step({"loss": 1.0}, step=1, run_agents=False, save_checkpoint=False)
    with pytest.raises(ValueError, match="must match the current training step"):
        adapter.report_evaluation({"val_loss": 0.8}, step=0)
    with pytest.raises(ValueError, match="must include the active goal metric"):
        adapter.report_evaluation({"accuracy": 0.9}, step=1)

    result = adapter.report_evaluation({"val_loss": 0.8}, step=1)

    assert result.state.step == 1
    assert result.state.metric("val_loss") == pytest.approx(0.8)
    assert result.state.diagnostics["observation_kind"] == "evaluation"
    assert any(event.kind == "step" and "evaluation" in event.message for event in result.events)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert result.state.history["val_loss"][-1][0] == 1
    assert result.state.history["val_loss"][-1][1] == pytest.approx(0.8)
    assert adapter.bridge.checkpoint_manager is not None
    assert adapter.bridge.checkpoint_manager.load_step(1) is None
    adapter.finish()


@pytest.mark.parametrize("agent_wrapper", [CompositeAgent, ChainedAgent])
def test_foreign_bridge_passes_maximize_goal_through_composed_agents(tmp_path, agent_wrapper) -> None:
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    agent = agent_wrapper([
        AdaptiveLRAgent(
            patience=2,
            reduce_factor=0.5,
            min_delta=0.0,
            metric=None,
            direction=None,
            window=3,
        )
    ])
    exp = (
        Experiment("foreign-reward-goal")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="reward", direction="max", target=None, max_steps=8)
        .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=1e-4, max_lr=1.0))
        .agent(agent)
    )
    adapter = exp.foreign_adapter(optimizer=optimizer)

    for step, reward in enumerate((0.1, 0.2, 0.3, 0.3, 0.3), start=1):
        result = adapter.report_step(
            {"reward": reward},
            step=step,
            learning_rate=optimizer.param_groups[0]["lr"],
        )
        assert result.should_stop is False
        if step < 5:
            assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    adapter.finish()


def test_goal_aware_agent_receives_an_isolated_goal_snapshot(tmp_path) -> None:
    class MutatingGoalAgent(BaseAgent):
        def observe_with_goal(self, state, goal):
            goal.direction = "min"

    bridge = (
        Experiment("isolated-goal-context")
        .artifacts(tmp_path)
        .goal(primary_metric="reward", direction="max", target=None, max_steps=5)
        .agent(MutatingGoalAgent())
        .bridge()
    )

    bridge.observe_step(metrics={"reward": 0.1}, step=1, save_checkpoint=False)

    assert bridge.goal.direction == "max"


def test_foreign_resume_restores_agent_state_and_rejects_changed_configuration(tmp_path) -> None:
    def experiment(agent):
        return (
            Experiment("foreign-agent-resume")
            .artifacts(tmp_path)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=5)
            .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=0))
            .agent(agent)
        )

    source_agent = AdaptiveLRAgent(patience=2, reduce_factor=0.5, window=3)
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    source = experiment(source_agent).foreign_adapter(optimizer=optimizer)
    source.report_step({"loss": 1.0}, step=1, learning_rate=0.1)

    checkpoint = source.bridge.checkpoint_manager.load_step(1)
    assert checkpoint is not None
    assert checkpoint["agent_state"]["entries"][0]["state"]["recent_losses"] == [1.0]

    resumed_agent = AdaptiveLRAgent(patience=2, reduce_factor=0.5, window=3)
    resumed_optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    resumed = experiment(resumed_agent).resume().foreign_adapter(optimizer=resumed_optimizer)

    assert resumed.bridge.state.step == 1
    assert resumed_agent.checkpoint_state() == source_agent.checkpoint_state()
    resumed.report_step({"loss": 0.9}, step=2, learning_rate=resumed_optimizer.param_groups[0]["lr"])
    assert resumed_agent.checkpoint_state()["recent_losses"] == [1.0, 0.9]

    changed_optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    with pytest.raises(ValueError, match="agent configuration does not match"):
        experiment(AdaptiveLRAgent(patience=4, reduce_factor=0.5, window=3)).resume().foreign_adapter(
            optimizer=changed_optimizer
        )
    assert changed_optimizer.param_groups[0]["lr"] == pytest.approx(0.1)


def test_pytorch_loop_adapter_sets_framework_tag(tmp_path) -> None:
    exp = (
        Experiment("pytorch-adapter")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.05)
        .goal(primary_metric="loss", direction="min", max_steps=2)
    )
    adapter = PyTorchLoopAdapter(bridge=exp.bridge())
    result = adapter.report_step({"loss": 0.5}, step=1)
    assert result.state.diagnostics.get("framework") == "pytorch"


def test_yolo_callbacks_epoch_report(tmp_path) -> None:
    exp = (
        Experiment("yolo-adapter")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.01)
        .goal(primary_metric="loss", direction="min", max_steps=3)
    )
    adapter = ForeignTrainerAdapter(bridge=exp.bridge())
    callbacks = YOLOWeTrainCallbacks(adapter=adapter)
    trainer = SimpleNamespace(
        epoch=0,
        metrics={"loss": 0.4, "mAP50": 0.1},
        optimizer=SimpleNamespace(param_groups=[{"lr": 0.01}]),
        stop_training=False,
    )
    callbacks.on_train_epoch_end(trainer)
    assert callbacks.last_result is not None
    assert callbacks.last_result.state.metric("loss") == pytest.approx(0.4)


def test_attach_yolo_callbacks_registers_hooks() -> None:
    registered: list[str] = []

    class _Model:
        def add_callback(self, name: str, fn: object) -> None:
            registered.append(name)

    callbacks = YOLOWeTrainCallbacks(adapter=ForeignTrainerAdapter(bridge=Experiment("y").bridge()))
    attach_yolo_callbacks(_Model(), callbacks)
    assert "on_fit_epoch_end" in registered
    assert "on_train_epoch_end" not in registered
    assert "on_train_start" in registered
    assert "on_train_end" in registered


def test_llamafactory_callback_on_log(tmp_path) -> None:
    exp = (
        Experiment("lf-adapter")
        .artifacts(tmp_path)
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="loss", direction="min", max_steps=10)
    )
    cb = LLaMAFactoryWeTrainCallback(adapter=exp.foreign_adapter())
    state = SimpleNamespace(global_step=3, epoch=0.5)
    control = SimpleNamespace(should_training_stop=False)
    cb.on_log(None, state, control, logs={"loss": 1.25, "learning_rate": 2e-4})
    assert cb.last_result is not None
    assert cb.last_result.state.step == 3
    assert cb.last_result.state.metric("loss") == pytest.approx(1.25)

    built = build_llamafactory_callback(exp.bridge())
    assert hasattr(built, "on_log")


def test_run_foreign_autotrain_selects_best_trial() -> None:
    def launch(params):
        lr = float(params["lr"])
        return {"metrics": {"loss": abs(lr - 0.01)}, "status": "completed"}

    report = run_foreign_autotrain(
        question="Which lr is closest to 0.01?",
        trials=[
            ForeignTrialConfig(name="low", params={"lr": 0.001}),
            ForeignTrialConfig(name="mid", params={"lr": 0.01}),
            ForeignTrialConfig(name="high", params={"lr": 0.1}),
        ],
        launch=launch,
        primary_metric="loss",
        direction="min",
    )
    assert report.best_run is not None
    assert report.best_run.proposal_id == "mid"
    assert report.best_run.metric == pytest.approx(0.0)


def test_foreign_adapter_multi_channel_writeback_and_hooks(tmp_path) -> None:
    trainer_args = SimpleNamespace(max_grad_norm=1.0, entropy_coeff=0.01, kl_coef=0.05)
    hooked: dict[str, float] = {}
    exp = (
        Experiment("foreign-multi-writeback")
        .artifacts(tmp_path)
        .optimizer("adamw", learning_rate=1e-3)
        .goal(primary_metric="loss", direction="min", max_steps=5)
        .interventions(InterventionPolicy.rl_stability())
        .agent(
            EntropyCollapseAgent(
                min_entropy=0.05,
                reduce_lr=False,
                boost_entropy_coeff=True,
                entropy_coeff_boost=0.02,
                cooldown_steps=1,
            )
        )
    )
    adapter = ForeignTrainerAdapter(bridge=exp.bridge(), trainer_args=trainer_args)
    adapter.register_writeback_hook(
        "adjust_entropy_coefficient",
        lambda val: hooked.__setitem__("entropy_coeff", float(val)),
    )

    result = adapter.report_step({"loss": 0.5, "entropy": 0.001}, step=1)
    assert result.last_mutation is not None
    assert result.last_mutation.action == "adjust_entropy_coefficient"
    assert trainer_args.entropy_coeff == pytest.approx(0.02)
    assert hooked["entropy_coeff"] == pytest.approx(0.02)
    assert adapter.current_entropy_coefficient() == pytest.approx(0.02)


def test_foreign_adapter_distributed_rank_broadcast(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    exp_rank0 = (
        Experiment("dist-r0")
        .artifacts(tmp_path / "r0")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=5)
        .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=1, min_lr=1e-5, max_lr=0.2))
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
    )
    exp_rank1 = (
        Experiment("dist-r1")
        .artifacts(tmp_path / "r1")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=5)
        .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=1, min_lr=1e-5, max_lr=0.2))
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
    )

    opt0 = SimpleNamespace(param_groups=[{"lr": 0.1}])
    opt1 = SimpleNamespace(param_groups=[{"lr": 0.1}])
    adapter0 = ForeignTrainerAdapter(bridge=exp_rank0.bridge(), optimizer=opt0)
    adapter1 = ForeignTrainerAdapter(bridge=exp_rank1.bridge(), optimizer=opt1)
    for adapter in (adapter0, adapter1):
        adapter.bridge.graph.add_node(GraphNode("model", "model"))
    adapter0.bridge.graph.add_edge(GraphEdge("optimizer", "model", "controls", 0.4, {"owner": "rank0"}))
    adapter1.bridge.graph.add_edge(GraphEdge("optimizer", "model", "feeds", 1.0, {"owner": "rank1"}))

    shared_wire: list[object] = [None]

    class _FakeCollective:
        def __init__(self, rank: int) -> None:
            self.rank = rank
            self.world_size = 2

        @staticmethod
        def all_gather_object(report):
            # Sequential simulation covers payload application only; real Gloo
            # tests separately exercise cross-rank failure agreement.
            return [dict(report, rank=rank) for rank in range(2)]

        @staticmethod
        def broadcast_object(value: object, *, src: int = 0) -> object:
            if value is not None:
                shared_wire[0] = value
            else:
                value = shared_wire[0]
            return value

    collectives = (_FakeCollective(0), _FakeCollective(1))

    for step in (1, 2):
        monkeypatch.setattr(adapter0, "_dist_info", lambda: (True, 0, collectives[0]))
        res0 = adapter0.report_step({"loss": 1.0}, step=step, learning_rate=opt0.param_groups[0]["lr"])

        monkeypatch.setattr(adapter1, "_dist_info", lambda: (True, 1, collectives[1]))
        # Rank 1 reports a different metric that wouldn't trigger AdaptiveLR on its own,
        # proving it receives rank 0's broadcast mutation rather than deciding locally.
        res1 = adapter1.report_step({"loss": 1.0 - 0.1 * step}, step=step, learning_rate=opt1.param_groups[0]["lr"])

    assert opt0.param_groups[0]["lr"] == pytest.approx(0.05)
    assert opt1.param_groups[0]["lr"] == pytest.approx(0.05)
    assert res0.last_mutation is not None
    assert res1.last_mutation is not None
    assert res1.last_mutation.value == pytest.approx(0.05)
    assert adapter1.bridge.graph.edges == [GraphEdge("optimizer", "model", "controls", 0.4, {"owner": "rank0"})]
