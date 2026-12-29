"""Real two-process Gloo verification of a multi-resource control batch."""
import json
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.multiprocessing as mp

from wetrain import (
    AdaptiveLRAgent,
    AgentDecision,
    BaseAgent,
    DataWeightsBinding,
    EntropyCollapseAgent,
    Experiment,
    InterventionPolicy,
    InterventionRule,
    KLDivergenceGuard,
    NativeControlBinding,
    NumericLimit,
    RecoveryAgent,
    WorkUnit,
)
from wetrain.integrations import ForeignTrainerAdapter
from wetrain.integrations.hf_trainer import HFTrainerWeTrainCallback
from wetrain.memory.checkpoint import CheckpointManager

pytestmark = [pytest.mark.integration, pytest.mark.torch]


class _SetNativeClipAgent(BaseAgent):
    name = "set-native-clip-once"

    def decide(self, graph, state):
        return AgentDecision(
            action="adjust_max_grad_norm",
            reason="set the test trainer's governed gradient clip threshold",
            payload={"max_grad_norm": 0.5},
        )

    def apply(self, graph, mutations, decision):
        mutations.set_max_grad_norm(float(decision.payload["max_grad_norm"]))


class _SetLRWithRollbackAgent(BaseAgent):
    name = "distributed-lr-rollback"

    def decide(self, graph, state):
        if state.step == 1:
            return AgentDecision(
                action="adjust_learning_rate",
                reason="apply a governed rate under a distributed rollback watch",
                payload={"learning_rate": 0.5},
            )
        return None

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(float(decision.payload["learning_rate"]))


class _InjectedTorchGlooCollective:
    """Exercise the public ForeignCollective path over a real Gloo group."""

    @property
    def rank(self) -> int:
        return int(dist.get_rank())

    @property
    def world_size(self) -> int:
        return int(dist.get_world_size())

    def all_gather_object(self, value):
        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, value)
        return gathered

    def broadcast_object(self, value, *, src: int = 0):
        payload = [value]
        dist.broadcast_object_list(payload, src=src)
        return payload[0]


def _distributed_rollback_watch_worker(rank, directory):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'init-rollback-watch'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        experiment = (
            Experiment("foreign-distributed-rollback-watch")
            .artifacts(root / "artifacts")
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=5)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
            .rollback(window_steps=2, magnitude_guard_factor=None)
            .agent(_SetLRWithRollbackAgent())
        )
        optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
        adapter = experiment.foreign_adapter(optimizer=optimizer)
        pending_by_step = []
        for step, loss in ((1, 1.0), (2, 1.0), (3, 2.0)):
            adapter.report_step(
                {"loss": loss},
                step=step,
                learning_rate=float(optimizer.param_groups[0]["lr"]),
                save_checkpoint=False,
            )
            pending_by_step.append(len(adapter.bridge.active_rollback_guard().pending))
        record = {
            "pending_by_step": pending_by_step,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "interventions": adapter.bridge.intervention_tracker.to_dict(),
            "rollback": adapter.bridge.state.diagnostics.get("rollback"),
        }
        (root / f"rollback-watch-rank-{rank}.json").write_text(json.dumps(record))
        adapter.finish()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_distributed_foreign_control_payload_keeps_and_clears_rollback_watches(tmp_path):
    _spawn_bounded(_distributed_rollback_watch_worker, (str(tmp_path),))
    records = [
        json.loads((tmp_path / f"rollback-watch-rank-{rank}.json").read_text())
        for rank in (0, 1)
    ]
    assert [record["pending_by_step"] for record in records] == [[1, 1, 0], [1, 1, 0]]
    assert [record["learning_rate"] for record in records] == pytest.approx([0.1, 0.1])
    assert all(record["interventions"]["counts"] == {"adjust_learning_rate": 1} for record in records)
    assert records[0]["rollback"]["agent"] == "distributed-lr-rollback"


def _spawn_bounded(worker, args):
    context = mp.spawn(worker, args=args, nprocs=2, join=False)
    try:
        deadline = time.monotonic() + 90
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("foreign control workers did not finish within 90 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


def _worker(rank, directory):
    root = Path(directory)
    dist.init_process_group("gloo", init_method=f"file://{root / 'init'}", rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        experiment = (Experiment(f"rank-{rank}").artifacts(root / str(rank)).optimizer("sgd", learning_rate=0.001)
            .goal(primary_metric="loss", direction="min", max_steps=1)
            .interventions(InterventionPolicy.rl_stability(cooldown_steps=0))
            .agent(KLDivergenceGuard(max_kl=0.1, reduce_factor=0.5))
            .agent(EntropyCollapseAgent(reduce_lr=False, boost_entropy_coeff=True, entropy_coeff_boost=0.02)))
        optimizer = SimpleNamespace(param_groups=[{"lr": 0.001}, {"lr": 0.0001}])
        args = SimpleNamespace(entropy_coeff=0.01)
        adapter = ForeignTrainerAdapter(experiment.bridge(), optimizer=optimizer, trainer_args=args,
                                        safe_actions=("set_learning_rate", "adjust_entropy_coefficient"))
        callback = HFTrainerWeTrainCallback(
            adapter,
            work_unit_extractor=lambda _context: WorkUnit(
                count=rank + 1,
                name="samples",
                scope="rank_local",
            ),
        )
        control = SimpleNamespace(should_training_stop=False)
        callback.on_log(
            None,
            SimpleNamespace(global_step=1, epoch=0),
            control,
            logs={"loss": 1.0, "kl_divergence": 0.5, "entropy": 0.001},
        )
        result = callback.last_result
        assert result is not None
        record = {"lr": [group["lr"] for group in optimizer.param_groups], "entropy": args.entropy_coeff,
                  "counts": adapter.bridge.intervention_tracker.to_dict(), "graph": result.graph.snapshot(),
                  "status": result.state.status, "stop": result.should_stop,
                  "work_units": result.state.data["work_units"],
                  "work_unit_scope": result.state.data["work_unit_scope"],
                  "actions": [item.action for item in result.mutations],
                  "agent_state": [agent.checkpoint_state() for agent in experiment.agents]}
        (root / f"rank-{rank}.json").write_text(json.dumps(record))

        mismatch_experiment = (
            Experiment("rank-local-work-unit-mismatch")
            .artifacts(root / f"mismatch-{rank}")
            .optimizer("sgd", learning_rate=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=1)
        )
        mismatch_adapter = mismatch_experiment.foreign_adapter()
        try:
            mismatch_adapter.report_step(
                {"loss": 1.0},
                step=1,
                save_checkpoint=False,
                data={
                    "work_units": rank + 1,
                    "work_unit_name": "samples",
                    "work_unit_scope": "global",
                },
            )
            mismatch = {"error": None, "status": mismatch_adapter.bridge.state.status}
        except RuntimeError as exc:
            mismatch = {
                "error": str(exc),
                "status": mismatch_adapter.bridge.state.status,
                "step": mismatch_adapter.bridge.state.step,
            }
        (root / f"work-mismatch-rank-{rank}.json").write_text(json.dumps(mismatch))

        global_experiment = (
            Experiment("rank-local-work-unit-global")
            .artifacts(root / f"global-{rank}")
            .optimizer("sgd", learning_rate=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=1)
        )
        global_adapter = global_experiment.foreign_adapter()
        global_result = global_adapter.report_step(
            {"loss": 1.0},
            step=1,
            save_checkpoint=False,
            data={"work_units": 4, "work_unit_name": "samples", "work_unit_scope": "global"},
        )
        global_record = {
            "work_units": global_result.state.data["work_units"],
            "scope": global_result.state.data["work_unit_scope"],
        }
        (root / f"work-global-rank-{rank}.json").write_text(json.dumps(global_record))

        unscoped_experiment = (
            Experiment("rank-local-work-unit-unscoped")
            .artifacts(root / f"unscoped-{rank}")
            .optimizer("sgd", learning_rate=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=1)
        )
        unscoped_adapter = unscoped_experiment.foreign_adapter()
        try:
            unscoped_adapter.report_step(
                {"loss": 1.0},
                step=1,
                save_checkpoint=False,
                data={"work_units": 4, "work_unit_name": "samples"},
            )
            unscoped = {"error": None, "status": unscoped_adapter.bridge.state.status}
        except RuntimeError as exc:
            unscoped = {
                "error": str(exc),
                "status": unscoped_adapter.bridge.state.status,
                "step": unscoped_adapter.bridge.state.step,
            }
        (root / f"work-unscoped-rank-{rank}.json").write_text(json.dumps(unscoped))

        partial_experiment = (
            Experiment("rank-local-work-unit-partial")
            .artifacts(root / f"partial-{rank}")
            .optimizer("sgd", learning_rate=0.01)
            .goal(primary_metric="loss", direction="min", max_steps=1)
        )
        partial_adapter = partial_experiment.foreign_adapter()
        partial_data = (
            {"work_units": 4, "work_unit_name": "samples", "work_unit_scope": "global"}
            if rank == 0
            else None
        )
        try:
            partial_adapter.report_step(
                {"loss": 1.0}, step=1, save_checkpoint=False, data=partial_data
            )
            partial = {"error": None, "status": partial_adapter.bridge.state.status}
        except RuntimeError as exc:
            partial = {
                "error": str(exc),
                "status": partial_adapter.bridge.state.status,
                "step": partial_adapter.bridge.state.step,
            }
        (root / f"work-partial-rank-{rank}.json").write_text(json.dumps(partial))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_all_ranks_receive_full_mutation_batch_and_stop(tmp_path):
    _spawn_bounded(_worker, (str(tmp_path),))
    leader, replica = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in (0, 1)]
    assert leader == replica
    assert leader["lr"] == pytest.approx([0.0005, 0.00005])
    assert leader["entropy"] == pytest.approx(0.02)
    assert leader["work_units"] == 3.0
    assert leader["work_unit_scope"] == "global"
    assert len(leader["actions"]) == 2
    assert leader["counts"]["counts"] == {"adjust_learning_rate": 1, "adjust_entropy_coefficient": 1}
    assert leader["stop"] and leader["status"] == "max_steps_reached"

    mismatch = [
        json.loads((tmp_path / f"work-mismatch-rank-{rank}.json").read_text())
        for rank in (0, 1)
    ]
    assert mismatch[0] == mismatch[1]
    assert "global work-unit counts must match" in mismatch[0]["error"]
    assert mismatch[0]["status"] == "failed"
    assert mismatch[0]["step"] == 0

    global_records = [
        json.loads((tmp_path / f"work-global-rank-{rank}.json").read_text())
        for rank in (0, 1)
    ]
    assert global_records == [{"work_units": 4.0, "scope": "global"}] * 2

    unscoped = [
        json.loads((tmp_path / f"work-unscoped-rank-{rank}.json").read_text())
        for rank in (0, 1)
    ]
    assert unscoped[0] == unscoped[1]
    assert "work-unit scope must be explicit" in unscoped[0]["error"]
    assert unscoped[0]["status"] == "failed"
    assert unscoped[0]["step"] == 0

    partial = [
        json.loads((tmp_path / f"work-partial-rank-{rank}.json").read_text())
        for rank in (0, 1)
    ]
    assert partial[0] == partial[1]
    assert "all distributed ranks must provide" in partial[0]["error"]
    assert partial[0]["status"] == "failed"
    assert partial[0]["step"] == 0


def _distributed_resume_worker(rank, directory, phase):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / f'init-{phase}'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        agent = AdaptiveLRAgent(patience=2, reduce_factor=0.5, min_delta=0.0, window=3)
        experiment = (
            Experiment("distributed-agent-resume")
            .artifacts(root / "artifacts")
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=5)
            .interventions(InterventionPolicy.learning_rate(max_calls=3, cooldown_steps=0))
            .agent(agent)
        )
        if phase == "resume":
            original_delete_step = CheckpointManager.delete_step

            def synchronized_delete(manager, step):
                dist.barrier()
                return original_delete_step(manager, step)

            CheckpointManager.delete_step = synchronized_delete
            try:
                experiment.resume()
            finally:
                CheckpointManager.delete_step = original_delete_step

        optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
        adapter = experiment.foreign_adapter(optimizer=optimizer)
        steps = {"reference": (1, 2, 3, 4, 5), "start": (1, 2, 3, 4), "resume": (5,)}[phase]
        losses = {1: 1.0, 2: 0.8, 3: 0.6, 4: 0.6, 5: 0.6}
        result = None
        for step in steps:
            result = adapter.report_step({"loss": losses[step]}, step=step)
        assert result is not None

        state = agent.checkpoint_state()
        record = {
            "step": adapter.bridge.state.step,
            "status": adapter.bridge.state.status,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "actions": [mutation.action for mutation in result.mutations],
            "interventions": adapter.bridge.intervention_tracker.to_dict(),
            "agent_state": state,
            "loss_history": adapter.bridge.state.history.get("loss", []),
        }
        (root / f"{phase}-rank-{rank}.json").write_text(json.dumps(record))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_both_ranks_resume_agent_state_and_match_uninterrupted_decision(tmp_path):
    roots = {
        "reference": tmp_path / "reference",
        "start": tmp_path / "resumed",
        "resume": tmp_path / "resumed",
    }
    records = {}
    for phase, root in roots.items():
        _spawn_bounded(_distributed_resume_worker, (str(root), phase))
        rank_records = [
            json.loads((root / f"{phase}-rank-{rank}.json").read_text()) for rank in range(2)
        ]
        assert rank_records[0] == rank_records[1]
        records[phase] = rank_records[0]
        if phase == "resume":
            checkpoint_manager = CheckpointManager(
                root / "artifacts" / "distributed-agent-resume" / "checkpoints"
            )
            assert checkpoint_manager.list_steps() == [2, 3, 4, 5]

    assert records["start"]["step"] == 4
    assert records["start"]["agent_state"]["recent_losses"] == [0.8, 0.6, 0.6]
    reference = records["reference"]
    resumed = records["resume"]
    assert reference == resumed
    assert resumed["step"] == 5
    assert resumed["agent_state"]["recent_losses"] == [0.6, 0.6, 0.6]
    assert len(resumed["actions"]) == 1
    assert resumed["learning_rate"] == pytest.approx(0.05)


def _explicit_sidecar_worker(rank, directory, phase):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / f'init-{phase}'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        agent = AdaptiveLRAgent(patience=2, reduce_factor=0.5, min_delta=0.0, window=3)
        experiment = (
            Experiment("foreign-explicit-sidecar")
            .artifacts(root / "artifacts")
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=3)
            .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0))
            .agent(agent)
        )
        optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
        adapter = ForeignTrainerAdapter(experiment.bridge(), optimizer=optimizer)
        if phase == "publish":
            adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)
            published = adapter.publish_checkpoint(step=1, required=True)
            step = adapter.bridge.state.step
        elif phase == "hf-save":
            adapter.report_step({"loss": 1.0}, step=1, save_checkpoint=False)
            if rank == 0:
                HFTrainerWeTrainCallback(adapter).on_save(None, SimpleNamespace(global_step=1), SimpleNamespace())
            dist.barrier()
            assert adapter.bridge.checkpoint_manager.load_step(1) is not None
            published = True if rank == 0 else None
            adapter.report_step({"loss": 0.8}, step=2, save_checkpoint=False)
            step = adapter.bridge.state.step
        else:
            adapter.restore_checkpoint(step=1)
            adapter.restore_native_controls()
            adapter.report_step({"loss": 0.8}, step=2, save_checkpoint=False)
            published = None
            step = adapter.bridge.state.step
        record = {
            "step": step,
            "published": published is not None,
            "agent_state": agent.checkpoint_state(),
            "interventions": adapter.bridge.intervention_tracker.to_dict(),
            "checkpoint_steps": adapter.bridge.checkpoint_manager.list_steps(),
        }
        (root / f"{phase}-rank-{rank}.json").write_text(json.dumps(record))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_explicit_sidecar_publish_and_restore_are_collective(tmp_path):
    for phase in ("publish", "hf-save", "restore"):
        _spawn_bounded(_explicit_sidecar_worker, (str(tmp_path), phase))
        records = [
            json.loads((tmp_path / f"{phase}-rank-{rank}.json").read_text()) for rank in (0, 1)
        ]
        if phase in {"publish", "hf-save"}:
            assert records[0]["published"] and not records[1]["published"]
            assert {key: value for key, value in records[0].items() if key != "published"} == {
                key: value for key, value in records[1].items() if key != "published"
            }
        else:
            assert records[0] == records[1]
        assert all(record["checkpoint_steps"] == [1] for record in records)
        expected_step = 1 if phase == "publish" else 2
        assert all(record["step"] == expected_step for record in records)
        if phase in {"hf-save", "restore"}:
            assert records[0]["agent_state"]["recent_losses"] == [1.0, 0.8]
    assert records[0]["agent_state"]["recent_losses"] == [1.0, 0.8]


def _native_control_resume_worker(rank, directory):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'init-native-control-resume'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        native_config = {"max_grad_norm": 1.0}

        def experiment():
            return (
                Experiment("foreign-native-control-resume")
                .artifacts(root / "artifacts")
                .optimizer("sgd", learning_rate=0.1)
                .goal(primary_metric="loss", direction="min", max_steps=2)
                .interventions(
                    InterventionPolicy(
                        {
                            "adjust_max_grad_norm": InterventionRule(
                                max_calls=1,
                                numeric_limits={"max_grad_norm": NumericLimit(min_value=0.0, max_value=1.0)},
                            )
                        }
                    )
                )
                .agent(_SetNativeClipAgent())
            )

        def binding():
            return NativeControlBinding(
                action="adjust_max_grad_norm",
                read=lambda: native_config["max_grad_norm"],
                write=lambda value: native_config.update(max_grad_norm=value),
                target="gloo_test_trainer.max_grad_norm",
            )

        source = experiment().foreign_adapter(control_bindings={"adjust_max_grad_norm": binding()})
        source.report_step({"loss": 1.0}, step=1)
        assert native_config["max_grad_norm"] == 0.5

        # Simulate the native checkpoint's older value while keeping its paired sidecar.
        native_config["max_grad_norm"] = 1.0
        resumed = experiment().foreign_adapter(control_bindings={"adjust_max_grad_norm": binding()})
        resumed.restore_checkpoint(step=1)
        applied = resumed.restore_native_controls()
        record = {
            "value": native_config["max_grad_norm"],
            "applied": [(item.action, item.value, item.target) for item in applied],
            "counts": resumed.bridge.intervention_tracker.counts,
            "step": resumed.bridge.state.step,
        }
        (root / f"native-control-resume-rank-{rank}.json").write_text(json.dumps(record))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_both_ranks_replay_governed_native_controls_after_sidecar_restore(tmp_path):
    _spawn_bounded(_native_control_resume_worker, (str(tmp_path),))
    records = [
        json.loads((tmp_path / f"native-control-resume-rank-{rank}.json").read_text())
        for rank in (0, 1)
    ]
    assert records[0] == records[1]
    assert records[0]["value"] == pytest.approx(0.5)
    assert records[0]["applied"] == [
        ["adjust_max_grad_norm", 0.5, "gloo_test_trainer.max_grad_norm"]
    ]
    assert records[0]["counts"] == {"adjust_max_grad_norm": 1}
    assert records[0]["step"] == 1


def _native_session_error_worker(rank, directory, failing_rank):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'init'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        experiment = (
            Experiment(f"native-session-error-{rank}")
            .artifacts(root / str(rank))
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=2)
            .agent(RecoveryAgent())
        )
        adapter = ForeignTrainerAdapter(
            experiment.bridge(),
            optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]),
        )
        caught = None
        try:
            with adapter.native_training_session():
                # Simulate an integration callback finishing while native
                # teardown is still able to fail on another rank.
                adapter.finish(status="goal_reached")
                if rank == failing_rank:
                    raise ValueError(f"rank {rank} native training failed")
        except BaseException as exc:  # noqa: BLE001
            caught = repr(exc)
        state = adapter.bridge.state
        record = {
            "caught": caught,
            "status": state.status,
            "can_recover": state.diagnostics.get("can_recover"),
            "recovery_required": state.diagnostics.get("mutation_recovery_required", False),
            "phase": state.diagnostics.get("foreign_control_error", {}).get("phase"),
            "distributed_errors": state.diagnostics.get("native_training_session_errors"),
            "finished": adapter.bridge._finished,
        }
        (root / f"native-session-rank-{rank}.json").write_text(json.dumps(record))
    finally:
        dist.destroy_process_group()


def _failure_worker(rank, directory, scenario):
    root = Path(directory)
    dist.init_process_group("gloo", init_method=f"file://{root / 'init'}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        experiment = (Experiment(f"failure-{rank}").artifacts(root / str(rank))
            .optimizer("sgd", learning_rate=0.1).goal(primary_metric="loss", direction="min", max_steps=10)
            .interventions(InterventionPolicy.learning_rate(cooldown_steps=0))
            .agent(KLDivergenceGuard(max_kl=0.2 if scenario == "agent_configuration_mismatch" and rank == 1 else 0.1,
                                     reduce_factor=0.5)))
        optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
        adapter_options = {}
        if scenario == "metric_reducer_output_mismatch":
            adapter_options = {
                "distributed_metric_reducer": lambda _rank_metrics: {"loss": float(rank)},
                "distributed_metric_reducer_id": "rank-dependent-test-reducer-v1",
            }
        adapter = ForeignTrainerAdapter(experiment.bridge(), optimizer=optimizer, **adapter_options)
        checkpoints, hooks = [], []

        def checkpoint():
            if scenario == "checkpoint_failure":
                raise OSError("checkpoint storage unavailable")
            checkpoints.append(optimizer.param_groups[0]["lr"])

        def hook(value):
            hooks.append(value)
            if scenario == "hook_failure" and rank == 1:
                raise OSError("rank 1 native write-back rejected")

        adapter.bridge.save_checkpoint = checkpoint
        adapter.register_writeback_hook("set_learning_rate", hook)
        if scenario == "contract_mismatch" and rank == 1:
            adapter.apply_learning_rate = False
        if scenario == "observe_failure" and rank == 0:
            def observe(**kwargs):
                raise ValueError("rank 0 observation failed")
            adapter.bridge.observe_step = observe
        if scenario == "payload_failure" and rank == 0:
            adapter.bridge.graph.mutate_node("optimizer", unpicklable=lambda: None)
        if scenario == "replica_failed" and rank == 1:
            adapter.bridge.state.status = "failed"
        if scenario == "observation_only_stop":
            if rank == 0:
                adapter.bridge.state.status = "stopped_by_operator"
            else:
                adapter.bridge.state.optimization["stale"] = 1.0
                adapter.bridge.state.data["stale"] = 1.0
        error, stop = None, False
        try:
            if scenario == "evaluation_metric_mismatch":
                result = adapter.report_evaluation(
                    {"loss": 1.0} if rank == 0 else {"accuracy": 1.0},
                    step=0,
                    run_agents=False,
                )
            elif scenario in {"metric_mismatch", "metric_reducer_output_mismatch"}:
                result = adapter.report_step(
                    {"loss": 1.0 if rank == 0 else 0.5, "kl_divergence": 0.5},
                    step=1,
                    run_agents=False,
                )
            else:
                result = adapter.report_step(
                    {"loss": 1.0, "kl_divergence": 0.5},
                    step=rank + 1 if scenario == "step_mismatch" else 1,
                    learning_rate="bad" if scenario == "invalid_observation" and rank == 1 else None,
                    run_agents=scenario != "observation_only_stop" and (scenario != "mixed_agent_flags" or rank == 0),
                )
            stop = result.should_stop
        except RuntimeError as exc:
            error = str(exc)
        record = {"error": error, "stop": stop, "status": adapter.bridge.state.status,
                  "lr": optimizer.param_groups[0]["lr"], "checkpoints": checkpoints, "hooks": hooks,
                  "recovery": adapter.bridge.state.diagnostics.get("mutation_recovery_required", False),
                  "phase": adapter.bridge.state.diagnostics.get("foreign_control_error", {}).get("phase"),
                  "stale": "stale" in adapter.bridge.state.optimization or "stale" in adapter.bridge.state.data}
        (root / f"rank-{rank}.json").write_text(json.dumps(record))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("scenario,phase", [
    ("hook_failure", "write-back"), ("observe_failure", "observe"), ("payload_failure", "observe"),
    ("checkpoint_failure", "checkpoint"), ("step_mismatch", "native-control-read"),
    ("invalid_observation", "observe"), ("replica_failed", "observe"),
    ("evaluation_metric_mismatch", "native-control-read"),
    ("metric_mismatch", "native-control-read"),
    ("metric_reducer_output_mismatch", "distributed-metric-reduction"),
    ("agent_configuration_mismatch", "write-back"),
    ("contract_mismatch", "write-back"),
])
def test_failure_on_one_rank_stops_every_rank_before_checkpoint_publication(tmp_path, scenario, phase):
    _spawn_bounded(_failure_worker, (str(tmp_path), scenario))
    for rank in (0, 1):
        record = json.loads((tmp_path / f"rank-{rank}.json").read_text())
        assert record["error"], record
        assert record["status"] == "failed"
        assert record["recovery"]
        assert record["phase"] == phase
        assert record["checkpoints"] == []
        if phase == "observe":
            assert record["lr"] == 0.1
            assert record["hooks"] == []
        if scenario == "agent_configuration_mismatch":
            assert record["lr"] == 0.1
            assert record["hooks"] == []
        if scenario in {"metric_mismatch", "metric_reducer_output_mismatch"}:
            assert record["lr"] == 0.1
            assert record["hooks"] == []
        if scenario == "metric_reducer_output_mismatch":
            assert "distributed metric reducer results differ across ranks" in record["error"]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("failing_rank", [0, 1])
def test_native_training_session_propagates_rank_local_failure(tmp_path, failing_rank):
    _spawn_bounded(_native_session_error_worker, (str(tmp_path), failing_rank))
    for rank in (0, 1):
        record = json.loads((tmp_path / f"native-session-rank-{rank}.json").read_text())
        assert record["caught"]
        assert record["status"] == "failed"
        assert record["can_recover"] is False
        assert record["recovery_required"] is True
        assert record["phase"] == "native-training"
        assert record["finished"] is True
        assert record["distributed_errors"] == [
            f"rank {failing_rank}: ValueError('rank {failing_rank} native training failed')"
        ]
        if rank == failing_rank:
            assert f"rank {rank} native training failed" in record["caught"]
        else:
            assert "Native training failed on distributed rank(s)" in record["caught"]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("scenario", ["observation_only_stop", "mixed_agent_flags"])
def test_control_sync_remains_collective_when_agents_are_disabled(tmp_path, scenario):
    _spawn_bounded(_failure_worker, (str(tmp_path), scenario))
    records = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in (0, 1)]
    for record in records:
        assert record["error"] is None
        assert not record["stale"]
        assert not record["recovery"]
        if scenario == "observation_only_stop":
            assert record["stop"] and record["status"] == "stopped_by_operator"
            assert record["lr"] == 0.1
        else:
            assert record["lr"] == 0.05
            assert record["hooks"] == [0.05]
    assert records[0]["checkpoints"] == [records[0]["lr"]]
    assert records[1]["checkpoints"] == []


def _native_binding_worker(rank, directory, divergent):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'init'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        experiment = (
            Experiment(f"native-binding-{rank}")
            .artifacts(root / str(rank))
            .optimizer("external", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=2)
        )
        native = {"max_grad_norm": 0.5 + (0.1 * rank if divergent else 0.0)}
        binding = NativeControlBinding(
            action="adjust_max_grad_norm",
            read=lambda: native["max_grad_norm"],
            write=lambda value: native.update(max_grad_norm=value),
            target="distributed_trainer.max_grad_norm",
        )
        adapter = experiment.foreign_adapter(control_bindings={binding.action: binding})
        error = None
        try:
            adapter.report_step(
                {"loss": 1.0}, step=1, run_agents=False, save_checkpoint=False
            )
        except RuntimeError as exc:
            error = str(exc)
        record = {
            "error": error,
            "status": adapter.bridge.state.status,
            "recovery": adapter.bridge.state.diagnostics.get("mutation_recovery_required", False),
            "native": native["max_grad_norm"],
            "observed": adapter.bridge.state.optimization.get("max_grad_norm"),
        }
        (root / f"binding-rank-{rank}.json").write_text(json.dumps(record))
        adapter.finish()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("divergent", [False, True])
def test_native_binding_values_are_consistent_across_ranks(tmp_path, divergent):
    _spawn_bounded(_native_binding_worker, (str(tmp_path), divergent))
    records = [json.loads((tmp_path / f"binding-rank-{rank}.json").read_text()) for rank in (0, 1)]
    if divergent:
        assert all("native control values differ across ranks" in record["error"] for record in records)
        assert all(record["status"] == "failed" and record["recovery"] for record in records)
        assert all(record["observed"] is None for record in records)
        assert [record["native"] for record in records] == [0.5, 0.6]
    else:
        assert all(record["error"] is None for record in records)
        assert [record["observed"] for record in records] == [0.5, 0.5]
        assert all(record["status"] == "running" and not record["recovery"] for record in records)


def _ddp_lr_reference_worker(rank, directory, mode):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / f'init-{mode}'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(481)
        model = torch.nn.Linear(2, 1)
        ddp_model = torch.nn.parallel.DistributedDataParallel(model)
        optimizer = torch.optim.SGD(ddp_model.parameters(), lr=0.1, momentum=0.9)
        adapter = None
        experiment = None

        if mode in {"agent", "agent-injected-collective"}:
            class SetLRAfterFirstStep(BaseAgent):
                name = "distributed-lr-control"

                def decide(self, graph, state):
                    if state.step == 1:
                        return AgentDecision(
                            "adjust_learning_rate",
                            "match the native two-rank control reference",
                            {"learning_rate": 0.02},
                        )
                    return None

                def apply(self, graph, mutations, decision):
                    mutations.set_learning_rate(decision.payload["learning_rate"])

            experiment = (
                Experiment("foreign-ddp-native-control")
                .artifacts(root / f"artifacts-{mode}")
                .optimizer("sgd", learning_rate=0.1)
                .goal(primary_metric="loss", direction="min", max_steps=2)
                .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0, min_lr=1e-4, max_lr=0.1))
                .agent(SetLRAfterFirstStep())
            )
            adapter_kwargs = {"optimizer": optimizer}
            if mode == "agent-injected-collective":
                adapter_kwargs["distributed_collective"] = _InjectedTorchGlooCollective()
            adapter = experiment.foreign_adapter(**adapter_kwargs)

        used_lrs = []
        result = None
        for step in (1, 2, 3):
            inputs = torch.tensor([[float(rank + 1), float(step)]], dtype=torch.float32)
            targets = torch.tensor([[0.2 * rank - 0.1 * step]], dtype=torch.float32)
            used_lrs.append(float(optimizer.param_groups[0]["lr"]))
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(ddp_model(inputs), targets)
            loss.backward()
            optimizer.step()

            if adapter is not None:
                # This test gives both ranks one equally weighted sample, so
                # the framework reports their mean loss as a shared metric.
                global_loss = loss.detach().clone()
                dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
                global_loss /= dist.get_world_size()
                result = adapter.report_step(
                    {"loss": float(global_loss)},
                    step=step,
                    learning_rate=float(optimizer.param_groups[0]["lr"]),
                    save_checkpoint=False,
                )
                if result.should_stop:
                    break
            elif step == 1:
                optimizer.param_groups[0]["lr"] = 0.02
            elif step == 2:
                break

        parameter = next(ddp_model.module.parameters())
        record = {
            "used_lrs": used_lrs,
            "final_lr": float(optimizer.param_groups[0]["lr"]),
            "weight": ddp_model.module.weight.detach().tolist(),
            "bias": ddp_model.module.bias.detach().tolist(),
            "momentum": optimizer.state[parameter]["momentum_buffer"].detach().tolist(),
            "step": adapter.bridge.state.step if adapter is not None else None,
            "status": adapter.bridge.state.status if adapter is not None else None,
            "interventions": adapter.bridge.intervention_tracker.to_dict() if adapter is not None else None,
            "should_stop": result.should_stop if result is not None else None,
        }
        (root / f"ddp-{mode}-rank-{rank}.json").write_text(json.dumps(record))
        if adapter is not None:
            adapter.finish()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_agent_lr_matches_native_updates_and_rank_state(tmp_path):
    records = {}
    for mode in ("native", "agent", "agent-injected-collective"):
        _spawn_bounded(_ddp_lr_reference_worker, (str(tmp_path), mode))
        rank_records = [
            json.loads((tmp_path / f"ddp-{mode}-rank-{rank}.json").read_text()) for rank in (0, 1)
        ]
        assert rank_records[0] == rank_records[1]
        records[mode] = rank_records[0]

    native = records["native"]
    assert native["used_lrs"] == pytest.approx([0.1, 0.02])
    for mode in ("agent", "agent-injected-collective"):
        controlled = records[mode]
        assert controlled["used_lrs"] == pytest.approx([0.1, 0.02])
        assert controlled["final_lr"] == pytest.approx(0.02)
        assert controlled["step"] == 2 and controlled["should_stop"]
        assert controlled["interventions"]["counts"] == {"adjust_learning_rate": 1}
        for field in ("weight", "bias", "momentum"):
            torch.testing.assert_close(
                torch.tensor(controlled[field]),
                torch.tensor(native[field]),
                rtol=1e-6,
                atol=1e-7,
            )


class _SetDistributedDataWeightsAgent(BaseAgent):
    name = "set-distributed-data-weights"

    def decide(self, graph, state):
        if state.step == 1:
            return AgentDecision(
                "adjust_data_weights",
                "broadcast a source-weight change to every native rank",
                {"data_weights": {"general": 0.0, "hard": 1.0}},
            )
        return None

    def apply(self, graph, mutations, decision):
        mutations.set_data_weights(decision.payload["data_weights"])


def _distributed_data_weights_worker(rank, directory):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'init-data-weights'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        native = {"weights": {"general": 0.8, "hard": 0.2}}
        experiment = (
            Experiment("foreign-ddp-data-weights")
            .artifacts(root / f"artifacts-{rank}")
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=3)
            .interventions(
                InterventionPolicy({"adjust_data_weights": InterventionRule(max_calls=1, cooldown_steps=0)})
            )
            .agent(_SetDistributedDataWeightsAgent())
        )
        binding = DataWeightsBinding(
            read=lambda: native["weights"],
            write=lambda value: native.update(weights=dict(value)),
            target="toy_sampler.source_weights",
        )
        adapter = experiment.foreign_adapter(control_bindings={"adjust_data_weights": binding})

        consumed = []
        result = None
        for step in (1, 2):
            consumed.append(dict(native["weights"]))
            result = adapter.report_step({"loss": 1.0 / step}, step=step, save_checkpoint=False)

        record = {
            "consumed": consumed,
            "native": native["weights"],
            "observed": adapter.bridge.state.data["data_weights"],
            "counts": adapter.bridge.intervention_tracker.to_dict(),
            "actions": [mutation.action for mutation in adapter.applied],
            "stop": result.should_stop,
        }
        (root / f"data-weights-rank-{rank}.json").write_text(json.dumps(record))
        adapter.finish()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_data_weight_binding_broadcasts_and_applies_on_every_rank(tmp_path):
    _spawn_bounded(_distributed_data_weights_worker, (str(tmp_path),))
    records = [
        json.loads((tmp_path / f"data-weights-rank-{rank}.json").read_text())
        for rank in (0, 1)
    ]

    assert records[0] == records[1]
    assert records[0]["consumed"] == [
        {"general": 0.8, "hard": 0.2},
        {"general": 0.0, "hard": 1.0},
    ]
    assert records[0]["native"] == records[0]["observed"] == {"general": 0.0, "hard": 1.0}
    assert records[0]["counts"]["counts"] == {"adjust_data_weights": 1}
    assert records[0]["actions"] == ["adjust_data_weights"]
