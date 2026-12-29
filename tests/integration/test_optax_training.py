"""Real JAX CPU/JIT updates, kept optional without changing collection counts."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import pickle
import socket
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping
from math import isclose
from pathlib import Path

import pytest

from wetrain import (
    BackendCapabilities,
    EarlyStoppingAgent,
    Experiment,
    InterventionPolicy,
    JaxDistributedCollective,
    WarmupLRAgent,
)
from wetrain.integrations import OptaxLoopAdapter, optax_learning_rate_binding
from wetrain.testing import (
    BackendRecoveryEvidence,
    BackendStopEvidence,
    BackendTrainingEvidence,
    assert_backend_recovery_contract,
    assert_backend_stop_contract,
    assert_backend_update_contract,
)

pytestmark = [pytest.mark.integration, pytest.mark.jax]


@pytest.fixture
def native_modules(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    jax = pytest.importorskip("jax")
    optax = pytest.importorskip("optax")
    return jax, pytest.importorskip("jax.numpy"), optax


def experiment(root, *, max_calls=1):
    return (Experiment("optax-real").artifacts(root).optimizer("optax", learning_rate=0.1).goal(max_steps=6)
            .interventions(InterventionPolicy.learning_rate(max_calls=max_calls))
            .agent(WarmupLRAgent(warmup_steps=1, target_lr=0.05)))


def assert_same_tree(jax, jnp, actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert bool(jnp.array_equal(a, b)), (a, b)


def _local_leaf_values(jax, numpy, tree):
    values = []
    for leaf in jax.tree.leaves(tree):
        shards = getattr(leaf, "addressable_shards", None)
        local = shards[0].data if shards else leaf
        values.append(numpy.asarray(jax.device_get(local)).tolist())
    return values


def _evidence_values_equal(left, right):
    if isinstance(left, (int, float)) and not isinstance(left, bool):
        if isinstance(right, (int, float)) and not isinstance(right, bool):
            return isclose(float(left), float(right), rel_tol=1e-7, abs_tol=1e-9)
        return False
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_evidence_values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _evidence_values_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _recovery_training_evidence(parameters, optimizer_state, trace):
    trajectory = [
        {
            "loss": float(step["loss"]),
            "used_lr": float(step["used_lr"]),
            "controlled_lr": float(step["controlled_lr"]),
            "should_stop": bool(step["should_stop"]),
        }
        for step in trace
    ]
    return BackendTrainingEvidence(
        model_state=parameters,
        optimizer_state=optimizer_state,
        trajectory=trajectory,
        updates=len(trajectory),
        controls={"adjust_learning_rate": [step["used_lr"] for step in trajectory]},
    )


def _local_tree_checkpoint(jax, numpy, tree, expected_sharding):
    values = []
    for leaf in jax.tree.leaves(tree):
        sharding = getattr(leaf, "sharding", None)
        if sharding is not None and sharding != expected_sharding:
            raise ValueError(f"native checkpoint leaf uses unexpected sharding: {sharding}")
        shards = getattr(leaf, "addressable_shards", None)
        local = shards[0].data if shards else leaf
        values.append(numpy.asarray(jax.device_get(local)).copy())
    return values


def _restore_local_tree(jax, numpy, template, local_values, sharding):
    leaves = jax.tree.leaves(template)
    if len(leaves) != len(local_values):
        raise ValueError("native checkpoint leaf count does not match the restored JAX tree")
    restored = []
    for leaf, local_value in zip(leaves, local_values, strict=True):
        if hasattr(leaf, "sharding") and hasattr(leaf, "shape"):
            local_array = numpy.asarray(local_value, dtype=leaf.dtype)
            restored.append(
                jax.make_array_from_process_local_data(
                    sharding,
                    local_array,
                    global_shape=tuple(leaf.shape),
                )
            )
        else:
            restored.append(local_value)
    return jax.tree.unflatten(jax.tree.structure(template), restored)


def _free_loopback_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _run_jax_process_pair(context, worker, artifact_dir):
    output_queue = context.Queue()
    coordinator_port = _free_loopback_port()
    processes = [
        context.Process(
            target=worker,
            args=(rank, coordinator_port, str(artifact_dir), output_queue),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()

    deadline = time.monotonic() + 120
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    still_running = [process for process in processes if process.is_alive()]
    for process in still_running:
        process.terminate()
    for process in still_running:
        process.join(5)

    results = []
    for _ in processes:
        try:
            results.append(output_queue.get(timeout=5))
        except Exception as exc:  # noqa: BLE001 - report child exits without a queue result clearly.
            results.append({"error": f"worker result unavailable: {exc!r}"})
    output_queue.close()
    output_queue.join_thread()

    assert not still_running, "JAX multi-host workers exceeded the 120 second test timeout"
    assert [process.exitcode for process in processes] == [0, 0]
    errors = [result["error"] for result in results if "error" in result]
    assert not errors, "\n".join(errors)
    assert sorted(result["rank"] for result in results) == [0, 1]
    return sorted(results, key=lambda result: result["rank"])


def _jax_multihost_optax_worker(rank, coordinator_port, artifact_dir, output_queue):
    jax = None
    initialized = False
    try:
        for variable in (
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
            "http_proxy", "https_proxy", "all_proxy", "no_proxy",
        ):
            os.environ.pop(variable, None)
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

        import jax as _jax

        jax = _jax
        jax.distributed.initialize(
            coordinator_address=f"127.0.0.1:{coordinator_port}",
            num_processes=2,
            process_id=rank,
            local_device_ids=[0],
            initialization_timeout=30,
            heartbeat_timeout_seconds=20,
            shutdown_timeout_seconds=20,
        )
        initialized = True

        import jax.numpy as jnp
        import numpy as np
        import optax
        from jax.sharding import Mesh, NamedSharding, PartitionSpec

        mesh = Mesh(np.asarray(jax.devices()), ("data",))
        replicated = NamedSharding(mesh, PartitionSpec())
        batch_sharding = NamedSharding(mesh, PartitionSpec("data", None))
        initial_params = jax.make_array_from_process_local_data(
            replicated,
            np.asarray([[0.3], [-0.2]], dtype=np.float32),
            global_shape=(2, 1),
        )
        inputs = jax.make_array_from_process_local_data(
            batch_sharding,
            np.asarray([[rank + 1.0, 1.0]], dtype=np.float32),
            global_shape=(2, 2),
        )
        targets = jax.make_array_from_process_local_data(
            batch_sharding,
            np.asarray([[0.2 * rank]], dtype=np.float32),
            global_shape=(2, 1),
        )

        collective = JaxDistributedCollective(max_payload_bytes=1024 * 1024)
        gathered = collective.all_gather_object({"rank": rank, "payload": "x" * (rank + 1)})
        broadcast = collective.broadcast_object(
            {"source": 1, "payload": [1, 2, 3]} if rank == 1 else None,
            src=1,
        )
        try:
            collective.all_gather_object(
                {"rank": rank, "payload": (lambda value: value) if rank == 1 else "serializable"}
            )
        except ValueError as exc:
            serialization_error = str(exc)
        else:
            raise AssertionError("a rank-local unpicklable control payload must fail collectively")
        after_error_gather = collective.all_gather_object({"rank": rank, "after_error": True})

        bounded_collective = JaxDistributedCollective(max_payload_bytes=1024)
        oversized_payload = "oversized-" * 2048
        try:
            bounded_collective.all_gather_object(
                {"rank": rank, "payload": oversized_payload if rank == 1 else "within-limit"}
            )
        except ValueError as exc:
            oversized_gather_error = str(exc)
        else:
            raise AssertionError("an over-limit rank-local control payload must fail every process")
        try:
            bounded_collective.broadcast_object(
                {"rank": rank, "payload": oversized_payload} if rank == 1 else None,
                src=1,
            )
        except ValueError as exc:
            oversized_broadcast_error = str(exc)
        else:
            raise AssertionError("an over-limit source control payload must fail every process")
        after_oversized_error_gather = bounded_collective.all_gather_object(
            {"rank": rank, "after_oversized_error": True}
        )

        mismatched_limit_collective = JaxDistributedCollective(
            max_payload_bytes=512 if rank == 0 else 2048
        )
        try:
            mismatched_limit_collective.all_gather_object({"rank": rank, "payload": "small"})
        except ValueError as exc:
            mismatched_gather_limit_error = str(exc)
        else:
            raise AssertionError("mismatched all-gather payload limits must fail every process")
        try:
            mismatched_limit_collective.broadcast_object(
                {"rank": rank} if rank == 1 else None,
                src=1,
            )
        except ValueError as exc:
            mismatched_broadcast_limit_error = str(exc)
        else:
            raise AssertionError("mismatched broadcast payload limits must fail every process")
        local_source = rank
        try:
            collective.broadcast_object(
                {"rank": rank} if rank == local_source else None,
                src=local_source,
            )
        except ValueError as exc:
            mismatched_source_error = str(exc)
        else:
            raise AssertionError("rank-local broadcast source disagreement must fail every process")
        invalid_source = 0 if rank == 0 else -1
        try:
            collective.broadcast_object(
                {"rank": rank} if rank == invalid_source else None,
                src=invalid_source,
            )
        except ValueError as exc:
            invalid_source_error = str(exc)
        else:
            raise AssertionError("a rank-local invalid broadcast source must fail every process")
        after_protocol_error_gather = collective.all_gather_object(
            {"rank": rank, "after_protocol_errors": True}
        )

        tx = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1, momentum=0.9)

        def make_experiment(agent):
            return (
                Experiment("jax-multihost-optax")
                .artifacts(Path(artifact_dir) / f"rank-{rank}")
                .optimizer("optax", learning_rate=0.1)
                .goal(primary_metric="loss", direction="min", max_steps=2)
                .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
                .agent(agent)
            )

        agent = WarmupLRAgent(warmup_steps=1, target_lr=0.05)
        experiment = make_experiment(agent)
        live = {"state": tx.init(initial_params)}
        controlled_params = initial_params
        native_state = tx.init(initial_params)
        native_params = initial_params
        adapter = OptaxLoopAdapter(
            experiment.bridge(),
            get_optimizer_state=lambda: live["state"],
            set_optimizer_state=lambda value: live.update(state=value),
            distributed_collective=collective,
        )
        capabilities = adapter.capabilities().to_dict()

        @jax.jit
        def native_step(params, state, batch_x, batch_y):
            def loss_fn(weights):
                return jnp.mean(jnp.square(batch_x @ weights - batch_y))

            loss, grad = jax.value_and_grad(loss_fn)(params)
            updates, next_state = tx.update(grad, state, params)
            return optax.apply_updates(params, updates), next_state, loss

        def set_reference_lr(state, value):
            hyperparams = dict(state.hyperparams)
            hyperparams["learning_rate"] = jnp.asarray(
                value,
                dtype=state.hyperparams["learning_rate"].dtype,
            )
            return state._replace(hyperparams=hyperparams)

        trace = []
        native_checkpoint_path = Path(artifact_dir) / f"native-rank-{rank}.pkl"
        for step_index in (1, 2):
            used_lr = float(live["state"].hyperparams["learning_rate"])
            native_params, native_state, native_loss = native_step(native_params, native_state, inputs, targets)
            controlled_params, live["state"], controlled_loss = native_step(
                controlled_params,
                live["state"],
                inputs,
                targets,
            )
            if step_index == 1:
                native_checkpoint_path.write_bytes(
                    pickle.dumps(
                        {
                            "params": _local_tree_checkpoint(jax, np, controlled_params, replicated),
                            "optimizer_state": _local_tree_checkpoint(jax, np, live["state"], replicated),
                        },
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                )
            result = adapter.report_step(
                {"loss": float(controlled_loss)},
                step=step_index,
                save_checkpoint=False,
            )
            if step_index == 1:
                adapter.publish_checkpoint(step=step_index, required=True)
            native_match = (
                float(native_loss) == float(controlled_loss)
                and _local_leaf_values(jax, np, native_params) == _local_leaf_values(jax, np, controlled_params)
            )
            native_state_without_lr = native_state._replace(
                hyperparams={key: value for key, value in native_state.hyperparams.items() if key != "learning_rate"}
            )
            controlled_state_without_lr = live["state"]._replace(
                hyperparams={key: value for key, value in live["state"].hyperparams.items() if key != "learning_rate"}
            )
            optimizer_match = _local_leaf_values(jax, np, native_state_without_lr) == _local_leaf_values(
                jax,
                np,
                controlled_state_without_lr,
            )
            trace.append(
                {
                    "step": step_index,
                    "loss": float(controlled_loss),
                    "used_lr": used_lr,
                    "native_lr": float(native_state.hyperparams["learning_rate"]),
                    "controlled_lr": float(live["state"].hyperparams["learning_rate"]),
                    "native_match": native_match,
                    "optimizer_match": optimizer_match,
                    "should_stop": result.should_stop,
                }
            )
            if step_index == 1:
                native_state = set_reference_lr(native_state, 0.05)

        source_agent_state = agent.checkpoint_state()
        source_parameters = _local_leaf_values(jax, np, controlled_params)
        source_optimizer_state = _local_leaf_values(jax, np, live["state"])
        source_interventions = dict(adapter.bridge.intervention_tracker.counts)
        source_status = adapter.bridge.state.status
        adapter.finish()

        final = {
            "rank": rank,
            "process_count": jax.process_count(),
            "gathered": gathered,
            "broadcast": broadcast,
            "serialization_error": serialization_error,
            "after_error_gather": after_error_gather,
            "oversized_gather_error": oversized_gather_error,
            "oversized_broadcast_error": oversized_broadcast_error,
            "after_oversized_error_gather": after_oversized_error_gather,
            "mismatched_gather_limit_error": mismatched_gather_limit_error,
            "mismatched_broadcast_limit_error": mismatched_broadcast_limit_error,
            "mismatched_source_error": mismatched_source_error,
            "invalid_source_error": invalid_source_error,
            "after_protocol_error_gather": after_protocol_error_gather,
            "trace": trace,
            "parameters": source_parameters,
            "optimizer_state": source_optimizer_state,
            "interventions": source_interventions,
            "status": source_status,
            "agent_state": source_agent_state,
            "capabilities": capabilities,
        }
        output_queue.put(final)
    except BaseException:
        output_queue.put({"rank": rank, "error": traceback.format_exc()})
    finally:
        if initialized and jax is not None:
            try:
                jax.distributed.shutdown()
            except Exception:  # noqa: BLE001 - process teardown is best effort after a reported failure.
                pass


def _jax_multihost_optax_resume_worker(rank, coordinator_port, artifact_dir, output_queue):
    jax = None
    initialized = False
    try:
        for variable in (
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
            "http_proxy", "https_proxy", "all_proxy", "no_proxy",
        ):
            os.environ.pop(variable, None)
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

        import jax as _jax

        jax = _jax
        jax.distributed.initialize(
            coordinator_address=f"127.0.0.1:{coordinator_port}",
            num_processes=2,
            process_id=rank,
            local_device_ids=[0],
            initialization_timeout=30,
            heartbeat_timeout_seconds=20,
            shutdown_timeout_seconds=20,
        )
        initialized = True

        import jax.numpy as jnp
        import numpy as np
        import optax
        from jax.sharding import Mesh, NamedSharding, PartitionSpec

        mesh = Mesh(np.asarray(jax.devices()), ("data",))
        replicated = NamedSharding(mesh, PartitionSpec())
        batch_sharding = NamedSharding(mesh, PartitionSpec("data", None))
        initial_params = jax.make_array_from_process_local_data(
            replicated,
            np.asarray([[0.3], [-0.2]], dtype=np.float32),
            global_shape=(2, 1),
        )
        inputs = jax.make_array_from_process_local_data(
            batch_sharding,
            np.asarray([[rank + 1.0, 1.0]], dtype=np.float32),
            global_shape=(2, 2),
        )
        targets = jax.make_array_from_process_local_data(
            batch_sharding,
            np.asarray([[0.2 * rank]], dtype=np.float32),
            global_shape=(2, 1),
        )
        tx = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1, momentum=0.9)

        artifact_root = Path(artifact_dir)
        native_checkpoint = pickle.loads(
            (artifact_root / f"native-rank-{rank}.pkl").read_bytes()
        )
        resumed_params = _restore_local_tree(
            jax,
            np,
            initial_params,
            native_checkpoint["params"],
            replicated,
        )
        resumed_state = _restore_local_tree(
            jax,
            np,
            tx.init(initial_params),
            native_checkpoint["optimizer_state"],
            replicated,
        )
        native_checkpoint_loaded = True
        resumed_live = {"state": resumed_state}
        resumed_agent = WarmupLRAgent(warmup_steps=1, target_lr=0.05)
        resumed_experiment = (
            Experiment("jax-multihost-optax")
            .artifacts(artifact_root / f"rank-{rank}")
            .optimizer("optax", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=2)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
            .agent(resumed_agent)
        )
        collective = JaxDistributedCollective(max_payload_bytes=1024 * 1024)
        resumed_adapter = OptaxLoopAdapter(
            resumed_experiment.bridge(),
            get_optimizer_state=lambda: resumed_live["state"],
            set_optimizer_state=lambda value: resumed_live.update(state=value),
            distributed_collective=collective,
        )
        capabilities = resumed_adapter.capabilities().to_dict()
        resumed_adapter.restore_checkpoint(step=1)
        wetrain_sidecar_loaded = resumed_adapter.bridge.state.step == 1
        native_lr_before_replay = resumed_adapter.current_learning_rate()
        replayed_controls = resumed_adapter.restore_native_controls()

        @jax.jit
        def native_step(params, state, batch_x, batch_y):
            def loss_fn(weights):
                return jnp.mean(jnp.square(batch_x @ weights - batch_y))

            loss, grad = jax.value_and_grad(loss_fn)(params)
            updates, next_state = tx.update(grad, state, params)
            return optax.apply_updates(params, updates), next_state, loss

        resumed_lr = resumed_adapter.current_learning_rate()
        resumed_params, resumed_live["state"], resumed_loss = native_step(
            resumed_params,
            resumed_live["state"],
            inputs,
            targets,
        )
        result = resumed_adapter.report_step(
            {"loss": float(resumed_loss)},
            step=2,
            save_checkpoint=False,
        )
        final = {
            "rank": rank,
            "process_count": jax.process_count(),
            "native_lr_before_replay": native_lr_before_replay,
            "replayed_lr": resumed_lr,
            "replayed_controls": [(item.action, item.value, item.target) for item in replayed_controls],
            "loss": float(resumed_loss),
            "parameters": _local_leaf_values(jax, np, resumed_params),
            "optimizer_state": _local_leaf_values(jax, np, resumed_live["state"]),
            "agent_state": resumed_agent.checkpoint_state(),
            "interventions": dict(resumed_adapter.bridge.intervention_tracker.counts),
            "should_stop": result.should_stop,
            "status": resumed_adapter.bridge.state.status,
            "resumed_from_step": 1,
            "native_checkpoint_loaded": native_checkpoint_loaded,
            "wetrain_sidecar_loaded": wetrain_sidecar_loaded,
            "capabilities": capabilities,
        }
        resumed_adapter.finish()
        output_queue.put(final)
    except BaseException:
        output_queue.put({"rank": rank, "error": traceback.format_exc()})
    finally:
        if initialized and jax is not None:
            try:
                jax.distributed.shutdown()
            except Exception:  # noqa: BLE001 - process teardown is best effort after a reported failure.
                pass


def test_two_process_jax_collective_controls_and_recovers_after_process_restart(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("optax")

    context = mp.get_context("spawn")
    source_results = _run_jax_process_pair(context, _jax_multihost_optax_worker, tmp_path)
    resumed_results = _run_jax_process_pair(context, _jax_multihost_optax_resume_worker, tmp_path)
    source_by_rank = {result["rank"]: result for result in source_results}
    resumed_by_rank = {result["rank"]: result for result in resumed_results}
    expected_gather = [
        {"rank": 0, "payload": "x"},
        {"rank": 1, "payload": "xx"},
    ]
    assert all(result["process_count"] == 2 for result in source_results + resumed_results)
    assert all(result["gathered"] == expected_gather for result in source_results)
    assert all(result["broadcast"] == {"source": 1, "payload": [1, 2, 3]} for result in source_results)
    assert source_by_rank[0]["serialization_error"] == source_by_rank[1]["serialization_error"]
    assert "rank 1:" in source_by_rank[0]["serialization_error"]
    assert all(
        result["after_error_gather"] == [{"rank": 0, "after_error": True}, {"rank": 1, "after_error": True}]
        for result in source_results
    )
    assert source_by_rank[0]["oversized_gather_error"] == source_by_rank[1]["oversized_gather_error"]
    assert "rank 1:" in source_by_rank[0]["oversized_gather_error"]
    assert "exceeds 1024 bytes" in source_by_rank[0]["oversized_gather_error"]
    assert source_by_rank[0]["oversized_broadcast_error"] == source_by_rank[1]["oversized_broadcast_error"]
    assert "exceeds 1024 bytes" in source_by_rank[0]["oversized_broadcast_error"]
    assert all(
        result["after_oversized_error_gather"]
        == [{"rank": 0, "after_oversized_error": True}, {"rank": 1, "after_oversized_error": True}]
        for result in source_results
    )
    assert (
        source_by_rank[0]["mismatched_gather_limit_error"]
        == source_by_rank[1]["mismatched_gather_limit_error"]
    )
    assert "max_payload_bytes mismatch" in source_by_rank[0]["mismatched_gather_limit_error"]
    assert (
        source_by_rank[0]["mismatched_broadcast_limit_error"]
        == source_by_rank[1]["mismatched_broadcast_limit_error"]
    )
    assert "max_payload_bytes mismatch" in source_by_rank[0]["mismatched_broadcast_limit_error"]
    assert source_by_rank[0]["mismatched_source_error"] == source_by_rank[1]["mismatched_source_error"]
    assert "src" in source_by_rank[0]["mismatched_source_error"]
    assert source_by_rank[0]["invalid_source_error"] == source_by_rank[1]["invalid_source_error"]
    assert "src" in source_by_rank[0]["invalid_source_error"]
    assert all(
        result["after_protocol_error_gather"]
        == [{"rank": 0, "after_protocol_errors": True}, {"rank": 1, "after_protocol_errors": True}]
        for result in source_results
    )
    assert source_by_rank[0]["trace"] == source_by_rank[1]["trace"]
    assert source_by_rank[0]["parameters"] == source_by_rank[1]["parameters"]
    assert source_by_rank[0]["optimizer_state"] == source_by_rank[1]["optimizer_state"]
    assert all(result["interventions"] == {"adjust_learning_rate": 1} for result in source_results)
    assert all(result["status"] == "max_steps_reached" for result in source_results)
    trace = source_by_rank[0]["trace"]
    assert [step["used_lr"] for step in trace] == pytest.approx([0.1, 0.05])
    assert [step["controlled_lr"] for step in trace] == pytest.approx([0.05, 0.05])
    assert all(step["native_match"] and step["optimizer_match"] for step in trace), trace
    assert [step["should_stop"] for step in trace] == [False, True]
    for rank in (0, 1):
        source = source_by_rank[rank]
        resumed = resumed_by_rank[rank]
        capabilities = BackendCapabilities.from_dict(source["capabilities"])
        assert BackendCapabilities.from_dict(resumed["capabilities"]) == capabilities
        assert capabilities.name == "jax-optax"
        assert capabilities.for_action("adjust_learning_rate").supported
        assert capabilities.for_action("adjust_learning_rate").target == "optax.hyperparams.learning_rate"

        uninterrupted = BackendRecoveryEvidence(
            training=_recovery_training_evidence(source["parameters"], source["optimizer_state"], source["trace"]),
            agent_state=source["agent_state"],
            governance_state={"counts": source["interventions"], "status": source["status"]},
        )
        resumed_step_two = {
            "loss": resumed["loss"],
            "used_lr": resumed["replayed_lr"],
            "controlled_lr": resumed["replayed_lr"],
            "should_stop": resumed["should_stop"],
        }
        resumed_trace = [*source["trace"][:1], resumed_step_two]
        interrupted_resumed = BackendRecoveryEvidence(
            training=_recovery_training_evidence(
                resumed["parameters"], resumed["optimizer_state"], resumed_trace
            ),
            agent_state=resumed["agent_state"],
            governance_state={"counts": resumed["interventions"], "status": resumed["status"]},
            resumed_from_step=resumed["resumed_from_step"],
            native_checkpoint_loaded=resumed["native_checkpoint_loaded"],
            wetrain_sidecar_loaded=resumed["wetrain_sidecar_loaded"],
        )
        assert_backend_recovery_contract(
            capabilities,
            resumed_from_step=1,
            final_step=2,
            uninterrupted=lambda evidence=uninterrupted: evidence,
            interrupted_resumed=lambda evidence=interrupted_resumed: evidence,
            values_equal=_evidence_values_equal,
        )

    assert resumed_by_rank[0] == {**resumed_by_rank[1], "rank": 0}
    for rank in (0, 1):
        source = source_by_rank[rank]
        resumed = resumed_by_rank[rank]
        assert resumed["native_lr_before_replay"] == pytest.approx(0.1)
        assert resumed["replayed_lr"] == pytest.approx(0.05)
        assert resumed["replayed_controls"] == [
            ("adjust_learning_rate", 0.05, "optax.hyperparams.learning_rate")
        ]
        assert resumed["parameters"] == source["parameters"]
        assert resumed["optimizer_state"] == source["optimizer_state"]
        assert resumed["loss"] == pytest.approx(source["trace"][1]["loss"])
        assert resumed["agent_state"] == source["agent_state"]
        assert resumed["interventions"] == source["interventions"]
        assert resumed["status"] == source["status"] == "max_steps_reached"
        assert resumed["should_stop"] is True


@pytest.mark.parametrize("optimizer", ["sgd", "adamw"])
def test_demo_matches_unwrapped_native_training_and_honors_stop(tmp_path, native_modules, optimizer):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, str(root / "examples/optax_wetrain_demo.py"), "--root", str(tmp_path), "--optimizer", optimizer],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src"), "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1"},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    runs = report["runs"]
    assert report["backend"] == "cpu"
    assert runs["observe"]["parameters"] == runs["native"]["parameters"]
    assert runs["observe"]["optimizer_state_leaves"] == runs["native"]["optimizer_state_leaves"]
    assert runs["observe"]["interventions"] == {}
    assert runs["agent"]["used_learning_rates"] == pytest.approx([0.1] + [0.05] * 5)
    assert runs["agent"]["write_targets"] == ["optax.hyperparams.learning_rate"]
    assert runs["stop"]["steps"] == 2


@pytest.mark.parametrize("optimizer", ["sgd", "adamw"])
def test_jax_updates_satisfy_public_backend_update_contract(tmp_path, native_modules, optimizer):
    jax, jnp, optax = native_modules
    numpy = pytest.importorskip("numpy")
    steps = 4
    initial_lr = 0.1
    controlled_lr = 0.05

    def make_optimizer():
        if optimizer == "sgd":
            return optax.inject_hyperparams(optax.sgd)(learning_rate=initial_lr, momentum=0.9)
        return optax.inject_hyperparams(optax.adamw)(learning_rate=initial_lr, weight_decay=0.01)

    def make_experiment(root, agent=None):
        configured = (
            Experiment(f"optax-contract-{optimizer}")
            .artifacts(root)
            .optimizer("optax", learning_rate=initial_lr)
            .goal(primary_metric="loss", direction="min", max_steps=steps)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
        )
        if agent is not None:
            configured.agent(agent)
        return configured

    def make_native_step(tx):
        @jax.jit
        def native_step(params, state):
            loss, gradient = jax.value_and_grad(lambda value: jnp.sum(value ** 2))(params)
            updates, next_state = tx.update(gradient, state, params)
            return optax.apply_updates(params, updates), next_state, loss

        return native_step

    tx = make_optimizer()
    initial_params = jnp.asarray([1.0, -0.5], dtype=jnp.float32)
    probe_live = {"state": tx.init(initial_params)}
    probe_adapter = OptaxLoopAdapter(
        make_experiment(tmp_path / "capability-probe", WarmupLRAgent(warmup_steps=1, target_lr=controlled_lr)).bridge(),
        get_optimizer_state=lambda: probe_live["state"],
        set_optimizer_state=lambda value: probe_live.update(state=value),
    )
    capabilities = probe_adapter.capabilities()
    probe_adapter.finish(status="stopped")

    def run(mode):
        tx = make_optimizer()
        native_step = make_native_step(tx)
        params = jnp.asarray([1.0, -0.5], dtype=jnp.float32)
        live = {"state": tx.init(params)}
        adapter = None
        if mode in {"observe", "agent"}:
            agent = WarmupLRAgent(warmup_steps=1, target_lr=controlled_lr) if mode == "agent" else None
            adapter = OptaxLoopAdapter(
                make_experiment(tmp_path / f"{optimizer}-{mode}", agent).bridge(),
                get_optimizer_state=lambda: live["state"],
                set_optimizer_state=lambda value: live.update(state=value),
            )

        losses = []
        consumed_lrs = []
        for step in range(1, steps + 1):
            consumed_lrs.append(float(live["state"].hyperparams["learning_rate"]))
            params, live["state"], loss = native_step(params, live["state"])
            losses.append(float(loss))
            if mode == "native_reference" and step == 1:
                hyperparams = dict(live["state"].hyperparams)
                hyperparams["learning_rate"] = jnp.asarray(
                    controlled_lr,
                    dtype=live["state"].hyperparams["learning_rate"].dtype,
                )
                live["state"] = live["state"]._replace(hyperparams=hyperparams)
            if adapter is not None:
                result = adapter.report_step({"loss": float(loss)}, step=step, save_checkpoint=False)
                assert result.should_stop is (step == steps)

        evidence = BackendTrainingEvidence(
            model_state={
                "tree": str(jax.tree.structure(params)),
                "leaves": _local_leaf_values(jax, numpy, params),
            },
            optimizer_state={
                "tree": str(jax.tree.structure(live["state"])),
                "leaves": _local_leaf_values(jax, numpy, live["state"]),
            },
            trajectory={"losses": losses, "consumed_learning_rates": consumed_lrs},
            updates=steps,
            controls={"adjust_learning_rate": consumed_lrs},
        )
        if adapter is not None:
            adapter.finish()
        return evidence

    runs = {}

    def scenario(mode):
        def run_scenario():
            evidence = run(mode)
            runs[mode] = evidence
            return evidence

        return run_scenario

    expected_lrs = [initial_lr, controlled_lr, controlled_lr, controlled_lr]
    assert_backend_update_contract(
        capabilities,
        action="adjust_learning_rate",
        expected_control=expected_lrs,
        native_baseline=scenario("baseline"),
        observe_only=scenario("observe"),
        native_reference=scenario("native_reference"),
        agent_controlled=scenario("agent"),
        values_equal=_evidence_values_equal,
    )
    assert runs["agent"].controls["adjust_learning_rate"] == pytest.approx(expected_lrs)


@pytest.mark.parametrize("optimizer", ["sgd", "adamw"])
def test_jax_early_stopping_satisfies_public_backend_stop_contract(tmp_path, native_modules, optimizer):
    jax, jnp, optax = native_modules
    numpy = pytest.importorskip("numpy")
    stop_step = 3
    max_steps = 6
    initial_lr = 0.1

    def make_optimizer():
        if optimizer == "sgd":
            return optax.inject_hyperparams(optax.sgd)(learning_rate=initial_lr, momentum=0.9)
        return optax.inject_hyperparams(optax.adamw)(learning_rate=initial_lr, weight_decay=0.01)

    def make_experiment(root, agent=None):
        configured = (
            Experiment(f"optax-stop-contract-{optimizer}")
            .artifacts(root)
            .optimizer("optax", learning_rate=initial_lr)
            .goal(primary_metric="val_loss", direction="min", target=None, max_steps=max_steps)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
        )
        if agent is not None:
            configured.agent(agent)
        return configured

    def make_native_step(tx):
        @jax.jit
        def native_step(params, state):
            loss, gradient = jax.value_and_grad(lambda value: jnp.sum(value ** 2))(params)
            updates, next_state = tx.update(gradient, state, params)
            return optax.apply_updates(params, updates), next_state, loss

        return native_step

    tx = make_optimizer()
    initial_params = jnp.asarray([1.0, -0.5], dtype=jnp.float32)
    probe_live = {"state": tx.init(initial_params)}
    probe_adapter = OptaxLoopAdapter(
        make_experiment(
            tmp_path / "stop-capability-probe",
            EarlyStoppingAgent(metric="val_loss", patience=2, min_steps=1),
        ).bridge(),
        get_optimizer_state=lambda: probe_live["state"],
        set_optimizer_state=lambda value: probe_live.update(state=value),
    )
    capabilities = probe_adapter.capabilities()
    probe_adapter.finish(status="stopped")

    def run(mode):
        tx = make_optimizer()
        native_step = make_native_step(tx)
        params = jnp.asarray([1.0, -0.5], dtype=jnp.float32)
        live = {"state": tx.init(params)}
        adapter = None
        if mode == "agent":
            adapter = OptaxLoopAdapter(
                make_experiment(
                    tmp_path / f"{optimizer}-stop-agent",
                    EarlyStoppingAgent(metric="val_loss", patience=2, min_steps=1),
                ).bridge(),
                get_optimizer_state=lambda: live["state"],
                set_optimizer_state=lambda value: live.update(state=value),
            )

        losses = []
        consumed_lrs = []
        stop_signal_steps = []
        for step in range(1, max_steps + 1):
            consumed_lrs.append(float(live["state"].hyperparams["learning_rate"]))
            params, live["state"], loss = native_step(params, live["state"])
            losses.append(float(loss))
            if adapter is None:
                if step == stop_step:
                    stop_signal_steps.append(step)
                    break
            else:
                result = adapter.report_step(
                    {"loss": float(loss), "val_loss": 0.5},
                    step=step,
                    save_checkpoint=False,
                )
                if result.should_stop:
                    stop_signal_steps.append(step)
                    break

        evidence = BackendTrainingEvidence(
            model_state={
                "tree": str(jax.tree.structure(params)),
                "leaves": _local_leaf_values(jax, numpy, params),
            },
            optimizer_state={
                "tree": str(jax.tree.structure(live["state"])),
                "leaves": _local_leaf_values(jax, numpy, live["state"]),
            },
            trajectory={"losses": losses, "consumed_learning_rates": consumed_lrs},
            updates=len(losses),
            controls={"adjust_learning_rate": consumed_lrs},
        )
        if adapter is not None:
            adapter.finish()
        return BackendStopEvidence(evidence, stop_signal_steps=tuple(stop_signal_steps))

    assert_backend_stop_contract(
        capabilities,
        expected_stop_step=stop_step,
        native_reference=lambda: run("native"),
        agent_controlled=lambda: run("agent"),
        values_equal=_evidence_values_equal,
    )


@pytest.mark.parametrize("optimizer", ["sgd", "adamw"])
@pytest.mark.parametrize("max_calls", [0, 1])
def test_jit_updates_equal_manual_native_control_including_optimizer_state(tmp_path, native_modules, optimizer, max_calls):
    jax, jnp, optax = native_modules
    tx = (optax.inject_hyperparams(optax.sgd)(learning_rate=0.1, momentum=0.9) if optimizer == "sgd"
          else optax.inject_hyperparams(optax.adamw)(learning_rate=0.1, weight_decay=0.01))
    weights = jnp.array([1., -0.5], dtype=jnp.float32)
    reference_weights = weights
    live = {"state": tx.init(weights)}
    reference_state = live["state"]
    adapter = OptaxLoopAdapter(experiment(tmp_path, max_calls=max_calls).bridge(),
                               get_optimizer_state=lambda: live["state"],
                               set_optimizer_state=lambda value: live.update(state=value))

    @jax.jit
    def native_step(params, state):
        loss, grad = jax.value_and_grad(lambda p: jnp.sum(p ** 2))(params)
        updates, state = tx.update(grad, state, params)
        return optax.apply_updates(params, updates), state, loss

    for step in range(1, 7):
        reference_weights, reference_state, _ = native_step(reference_weights, reference_state)
        weights, live["state"], loss = native_step(weights, live["state"])
        before = live["state"]
        result = adapter.report_step({"loss": float(loss)}, step=step)
        if step == 1 and max_calls:
            hp = {**reference_state.hyperparams, "learning_rate": jnp.array(0.05, dtype=jnp.float32)}
            reference_state = reference_state._replace(hyperparams=hp)
            assert live["state"].inner_state is before.inner_state
            assert live["state"].count is before.count
            assert live["state"].hyperparams["learning_rate"].dtype == before.hyperparams["learning_rate"].dtype
            assert live["state"].hyperparams["learning_rate"].devices() == before.hyperparams["learning_rate"].devices()
        assert_same_tree(jax, jnp, weights, reference_weights)
        assert_same_tree(jax, jnp, live["state"], reference_state)
        assert result.should_stop == (step == 6)
    assert adapter.bridge.intervention_tracker.counts == ({"adjust_learning_rate": 1} if max_calls else {})
    assert adapter.capabilities().name == "jax-optax"
    adapter.finish()


def test_rejects_scheduled_lr_but_preserves_other_schedules(native_modules):
    _, jnp, optax = native_modules
    scheduled = optax.inject_hyperparams(optax.sgd)(learning_rate=optax.linear_schedule(0.1, 0.01, 10))
    state = scheduled.init(jnp.array(1.))
    writes = []
    with pytest.raises(ValueError, match="Scheduled"):
        optax_learning_rate_binding(lambda: state, writes.append)
    assert not writes
    tx = optax.inject_hyperparams(optax.adam)(learning_rate=0.1, b1=optax.linear_schedule(0.9, 0.8, 10))
    live = {"state": tx.init(jnp.array(1.))}
    binding = optax_learning_rate_binding(lambda: live["state"], lambda value: live.update(state=value))
    schedule_state = live["state"].hyperparams_states
    binding.write(0.05)
    _, updated = tx.update(jnp.array(1.), live["state"])
    assert float(updated.hyperparams["learning_rate"]) == pytest.approx(0.05)
    assert live["state"].hyperparams_states is schedule_state
    assert "b1" in updated.hyperparams_states


def test_native_checkpoint_can_resume_controlled_optimizer_without_resetting_state(tmp_path, native_modules):
    jax, jnp, optax = native_modules
    tx = optax.inject_hyperparams(optax.adam)(learning_rate=0.1)
    params = jnp.array([1., -1.])
    live = {"state": tx.init(params)}
    adapter = OptaxLoopAdapter(experiment(tmp_path / "first").bridge(), get_optimizer_state=lambda: live["state"],
                               set_optimizer_state=lambda value: live.update(state=value))
    updates, live["state"] = tx.update(2 * params, live["state"])
    params = optax.apply_updates(params, updates)
    adapter.report_step({"loss": float(jnp.sum(params ** 2))}, step=1)
    # Native persistence stays with the caller. This tests only native state,
    # not resumption of WeTrain governance/Agent history from a sidecar.
    checkpoint = tmp_path / "native.pkl"
    checkpoint.write_bytes(pickle.dumps(jax.device_get((params, live["state"]))))
    adapter.finish()
    restored_params, restored_state = jax.tree.map(jnp.asarray, pickle.loads(checkpoint.read_bytes()))
    resumed = {"state": restored_state}
    observer = OptaxLoopAdapter(Experiment("resumed").artifacts(tmp_path / "resumed")
                                .optimizer("optax", learning_rate=0.1).goal(max_steps=3).bridge(),
                                get_optimizer_state=lambda: resumed["state"],
                                set_optimizer_state=lambda value: resumed.update(state=value))
    for step in (2, 3):
        updates, live["state"] = tx.update(2 * params, live["state"])
        params = optax.apply_updates(params, updates)
        updates, resumed["state"] = tx.update(2 * restored_params, resumed["state"])
        restored_params = optax.apply_updates(restored_params, updates)
        observer.report_step({"loss": float(jnp.sum(restored_params ** 2))}, step=step)
        assert_same_tree(jax, jnp, (restored_params, resumed["state"]), (params, live["state"]))
    assert observer.current_learning_rate() == pytest.approx(0.05)
    observer.finish()


def test_multihost_requires_explicit_collective_and_torch_sync_is_rejected(tmp_path, native_modules, monkeypatch):
    jax, jnp, optax = native_modules
    state = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1).init(jnp.array(1.))
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    with pytest.raises(ValueError, match="multi-host"):
        OptaxLoopAdapter(experiment(tmp_path).bridge(), get_optimizer_state=lambda: state, set_optimizer_state=lambda value: None)
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    adapter = OptaxLoopAdapter(experiment(tmp_path).bridge(), get_optimizer_state=lambda: state, set_optimizer_state=lambda value: None)
    adapter.distributed_sync = True
    with pytest.raises(ValueError, match="torch distributed"):
        adapter.report_step({"loss": 1.0}, step=1)
    adapter.distributed_sync = False
    adapter.finish()
