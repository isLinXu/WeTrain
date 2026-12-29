from __future__ import annotations

import multiprocessing as mp
import traceback
from copy import deepcopy
from queue import Empty
from threading import Condition, Thread
from time import monotonic
from typing import Any

import pytest

from wetrain import AgentDecision, BaseAgent, Experiment, ForeignCollective, InterventionPolicy, LearningRateBinding
from wetrain.integrations._control_sync import ControlStepSync


class _InProcessGroup:
    """Exercise rank coordination without importing a framework runtime."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.condition = Condition()
        self.gathers: dict[int, dict[int, Any]] = {}
        self.gather_readers: dict[int, int] = {}
        self.broadcasts: dict[int, dict[str, Any]] = {}

    def all_gather(self, sequence: int, rank: int, value: Any) -> list[Any]:
        with self.condition:
            values = self.gathers.setdefault(sequence, {})
            values[rank] = deepcopy(value)
            self.condition.notify_all()
            deadline = monotonic() + 5
            while len(values) != self.world_size:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"collective {sequence} did not receive every rank")
                self.condition.wait(remaining)
            result = [deepcopy(values[index]) for index in range(self.world_size)]
            readers = self.gather_readers.get(sequence, 0) + 1
            self.gather_readers[sequence] = readers
            if readers == self.world_size:
                del self.gathers[sequence]
                del self.gather_readers[sequence]
            return result

    def broadcast(self, sequence: int, rank: int, value: Any, src: int) -> Any:
        with self.condition:
            slot = self.broadcasts.setdefault(sequence, {"readers": 0})
            if rank == src:
                slot["value"] = deepcopy(value)
                slot["ready"] = True
                self.condition.notify_all()
            deadline = monotonic() + 5
            while not slot.get("ready", False):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"broadcast {sequence} did not receive source rank {src}")
                self.condition.wait(remaining)
            result = deepcopy(slot["value"])
            slot["readers"] += 1
            if slot["readers"] == self.world_size:
                del self.broadcasts[sequence]
            return result


class _InProcessCollective:
    def __init__(self, group: _InProcessGroup, rank: int) -> None:
        self._group = group
        self.rank = rank
        self.world_size = group.world_size
        self._gather_sequence = 0
        self._broadcast_sequence = 0

    def all_gather_object(self, value: Any) -> list[Any]:
        sequence = self._gather_sequence
        self._gather_sequence += 1
        return self._group.all_gather(sequence, self.rank, value)

    def broadcast_object(self, value: Any, *, src: int = 0) -> Any:
        sequence = self._broadcast_sequence
        self._broadcast_sequence += 1
        return self._group.broadcast(sequence, self.rank, value, src)


class _QueueProcessCollective:
    """A spawn-safe test transport that moves control payloads between processes."""

    def __init__(self, rank: int, request_queue: Any, response_queues: list[Any]) -> None:
        self.rank = rank
        self.world_size = len(response_queues)
        self._request_queue = request_queue
        self._response_queues = response_queues
        self._gather_sequence = 0
        self._broadcast_sequence = 0

    def all_gather_object(self, value: Any) -> list[Any]:
        sequence = self._gather_sequence
        self._gather_sequence += 1
        if self.rank != 0:
            self._request_queue.put(("all_gather", sequence, self.rank, deepcopy(value)))
            operation, response_sequence, gathered = self._response_queues[self.rank].get(timeout=10)
            if operation != "all_gather" or response_sequence != sequence:
                raise RuntimeError("received a mismatched all-gather response")
            return gathered

        gathered_by_rank = {0: deepcopy(value)}
        deadline = monotonic() + 10
        while len(gathered_by_rank) < self.world_size:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("all-gather did not receive every process")
            try:
                operation, remote_sequence, remote_rank, remote_value = self._request_queue.get(timeout=remaining)
            except Empty as exc:
                raise TimeoutError("all-gather did not receive every process") from exc
            if operation != "all_gather" or remote_sequence != sequence:
                raise RuntimeError("processes entered different collective phases")
            if remote_rank == 0 or remote_rank in gathered_by_rank or not 0 <= remote_rank < self.world_size:
                raise ValueError("all-gather received an invalid or duplicate rank")
            gathered_by_rank[remote_rank] = remote_value

        gathered = [gathered_by_rank[rank] for rank in range(self.world_size)]
        for rank in range(1, self.world_size):
            self._response_queues[rank].put(("all_gather", sequence, deepcopy(gathered)))
        return gathered

    def broadcast_object(self, value: Any, *, src: int = 0) -> Any:
        sequence = self._broadcast_sequence
        self._broadcast_sequence += 1
        if self.rank == src:
            for rank in range(self.world_size):
                if rank != src:
                    self._response_queues[rank].put(("broadcast", sequence, deepcopy(value)))
            return value

        operation, response_sequence, broadcast = self._response_queues[self.rank].get(timeout=10)
        if operation != "broadcast" or response_sequence != sequence:
            raise RuntimeError("received a mismatched broadcast response")
        return broadcast


class _OneStepLRAgent(BaseAgent):
    name = "one-step-lr-agent"

    def decide(self, graph, state):
        if state.step == 1:
            return AgentDecision("adjust_learning_rate", "lower LR once", {"learning_rate": 0.05})
        return None

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(decision.payload["learning_rate"])


def _run_spawned_foreign_rank(
    rank: int,
    request_queue: Any,
    response_queues: list[Any],
    result_queue: Any,
    artifact_dir: str,
) -> None:
    try:
        native = {"learning_rate": 0.1}
        collective = _QueueProcessCollective(rank, request_queue, response_queues)
        experiment = (
            Experiment("spawned-foreign-collective")
            .artifacts(artifact_dir)
            .optimizer("sgd", learning_rate=native["learning_rate"])
            .goal(primary_metric="loss", direction="min", max_steps=2)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
            .agent(_OneStepLRAgent())
        )
        binding = LearningRateBinding(
            read=lambda: native["learning_rate"],
            write=lambda value: native.__setitem__("learning_rate", value),
            target="framework.optimizer.learning_rate",
        )
        adapter = experiment.foreign_adapter(
            distributed_collective=collective,
            learning_rate_binding=binding,
        )

        parameter = 1.0
        trace: list[tuple[float, float, float, bool]] = []
        for step in (1, 2):
            used_learning_rate = native["learning_rate"]
            parameter -= used_learning_rate
            result = adapter.report_step(
                {"loss": parameter**2},
                step=step,
                learning_rate=used_learning_rate,
                save_checkpoint=False,
            )
            trace.append((parameter, used_learning_rate, native["learning_rate"], result.should_stop))
            if result.should_stop:
                break

        result_queue.put(
            {
                "rank": rank,
                "trace": trace,
                "interventions": dict(adapter.bridge.intervention_tracker.counts),
                "status": adapter.bridge.state.status,
            }
        )
    except BaseException:  # surfaced in the parent test process
        result_queue.put({"rank": rank, "error": traceback.format_exc()})


def test_framework_neutral_collective_syncs_agent_control_on_all_ranks(tmp_path) -> None:
    group = _InProcessGroup(world_size=2)
    adapters = []
    native_lrs = [{"value": 0.1}, {"value": 0.1}]
    for rank in range(group.world_size):
        collective = _InProcessCollective(group, rank)
        assert isinstance(collective, ForeignCollective)
        experiment = (
            Experiment("foreign-collective-contract")
            .artifacts(tmp_path / f"rank-{rank}")
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", max_steps=2)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0))
            .agent(_OneStepLRAgent())
        )
        binding = LearningRateBinding(
            read=lambda state=native_lrs[rank]: state["value"],
            write=lambda value, state=native_lrs[rank]: state.update(value=value),
            target="framework.optimizer.learning_rate",
        )
        adapters.append(experiment.foreign_adapter(distributed_collective=collective, learning_rate_binding=binding))

    observed: list[list[tuple[float | None, bool]]] = [[], []]
    failures: list[BaseException] = []

    def run_rank(rank: int) -> None:
        try:
            adapter = adapters[rank]
            for step, loss in ((1, 1.0), (2, 0.5)):
                result = adapter.report_step(
                    {"loss": loss},
                    step=step,
                    learning_rate=native_lrs[rank]["value"],
                    save_checkpoint=False,
                )
                observed[rank].append((adapter.current_learning_rate(), result.should_stop))
        except BaseException as exc:  # surfaced in the joining test thread
            failures.append(exc)

    threads = [Thread(target=run_rank, args=(rank,)) for rank in range(group.world_size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=12)

    assert all(not thread.is_alive() for thread in threads), "collective test thread did not finish"
    assert failures == []
    assert observed == [[(0.05, False), (0.05, True)]] * 2
    assert [state["value"] for state in native_lrs] == [0.05, 0.05]
    assert [adapter.bridge.intervention_tracker.counts for adapter in adapters] == [
        {"adjust_learning_rate": 1},
        {"adjust_learning_rate": 1},
    ]


def test_collective_gather_must_preserve_rank_order() -> None:
    class ReorderedCollective:
        rank = 0
        world_size = 2

        def all_gather_object(self, value: Any) -> list[Any]:
            peer = dict(value, rank=0)
            return [value, peer]

        def broadcast_object(self, value: Any, *, src: int = 0) -> Any:
            return value

    with pytest.raises(RuntimeError, match="rank ordering"):
        ControlStepSync(ReorderedCollective(), sequence=0, step=1).run("preflight", lambda: None)


@pytest.mark.parametrize(
    "collective,match",
    [
        (type("BadRank", (), {"rank": True, "world_size": 2, "all_gather_object": lambda self, value: [value],
                               "broadcast_object": lambda self, value, *, src=0: value})(), "integers"),
        (type("BadWorld", (), {"rank": 2, "world_size": 2, "all_gather_object": lambda self, value: [value],
                               "broadcast_object": lambda self, value, *, src=0: value})(), "within"),
    ],
)
def test_foreign_collective_metadata_is_validated(tmp_path, collective, match) -> None:
    experiment = Experiment("invalid-foreign-collective").artifacts(tmp_path)
    with pytest.raises((TypeError, ValueError), match=match):
        experiment.foreign_adapter(distributed_collective=collective)


def test_foreign_collective_syncs_agent_control_across_spawned_processes(tmp_path) -> None:
    context = mp.get_context("spawn")
    request_queue = context.Queue()
    response_queues = [context.Queue() for _ in range(2)]
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=_run_spawned_foreign_rank,
            args=(rank, request_queue, response_queues, result_queue, str(tmp_path / f"rank-{rank}")),
        )
        for rank in range(2)
    ]

    try:
        for process in processes:
            process.start()
        deadline = monotonic() + 30
        while any(process.is_alive() for process in processes) and monotonic() < deadline:
            for process in processes:
                process.join(timeout=0.1)

        alive = [process for process in processes if process.is_alive()]
        assert alive == [], "spawned foreign collective processes did not finish"
        results = [result_queue.get(timeout=5) for _ in processes]
        errors = [result["error"] for result in results if "error" in result]
        assert errors == []
        assert all(process.exitcode == 0 for process in processes)

        by_rank = {result["rank"]: result for result in results}
        expected_trace = [(0.9, 0.1, 0.05, False), (0.85, 0.05, 0.05, True)]
        for rank in range(2):
            actual_trace = by_rank[rank]["trace"]
            for actual, expected in zip(actual_trace, expected_trace, strict=True):
                assert actual[:3] == pytest.approx(expected[:3])
                assert actual[3] is expected[3]
            assert by_rank[rank]["interventions"] == {"adjust_learning_rate": 1}
            assert by_rank[rank]["status"] == "max_steps_reached"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
        for process_queue in (request_queue, result_queue, *response_queues):
            process_queue.close()
            process_queue.join_thread()
