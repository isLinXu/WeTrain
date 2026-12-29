"""StorageAware memory reload + manifest mirroring tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from wetrain import InMemoryStorageBackend, InterventionPolicy, InterventionTracker, MutationOutcome
from wetrain.core.events import EventLog
from wetrain.core.goal import Goal
from wetrain.core.graph import Graph
from wetrain.core.runtime_core import _RuntimeCore
from wetrain.core.state import TrainingState
from wetrain.governance.rollback_guard import RollbackGuard
from wetrain.memory.checkpoint import StorageAwareExperimentMemory, build_memory_storage
from wetrain.orchestration.agent_orchestrator import AgentOrchestrator
from wetrain.orchestration.agent_shared import SharedTopic, read_governance, read_halt_intent
from wetrain.orchestration.orchestrator_base import AgentRuntimeServices


def test_storage_aware_memory_reloads_from_backend() -> None:
    storage = InMemoryStorageBackend()
    first = StorageAwareExperimentMemory(storage, prefix="run-a")
    first.append({"experiment": "e", "metrics": {"loss": 1.0}, "tags": {}})
    first.append({"experiment": "e", "metrics": {"loss": 0.5}, "tags": {}})

    second = build_memory_storage("run-a", storage=storage)
    assert len(second.records()) == 2
    assert second.best("loss", direction="min")["metrics"]["loss"] == 0.5


def test_storage_aware_outcomes_keep_timeline_identity() -> None:
    memory = StorageAwareExperimentMemory(InMemoryStorageBackend(), prefix="timeline-memory")

    def outcome(effect: float, timeline_id: str) -> dict[str, object]:
        return MutationOutcome(
            action="adjust_learning_rate",
            agent_name="replay-agent",
            applied_step=1,
            evaluated_step=2,
            metric_before=1.0,
            metric_after=0.5,
            trend_before=0.0,
            trend_after=-effect,
            causal_effect=effect,
            confidence=0.9,
            category="improved",
            timeline_id=timeline_id,
        ).to_dict()

    first = outcome(0.2, "timeline-a")
    replay = outcome(0.4, "timeline-b")
    for step, timeline_id, payloads in (
        (1, "timeline-a", [first]),
        (2, "timeline-a", [first]),
        (1, "timeline-b", [first, replay]),
    ):
        memory.append(
            {
                "experiment": "same-experiment",
                "step": step,
                "diagnostics": {"mutation_outcomes": payloads},
                "tags": {"timeline_id": timeline_id},
            }
        )

    entries = memory.outcomes_with_records()
    assert [entry[0].causal_effect for entry in entries] == [0.2, 0.4]
    assert [entry[1]["tags"]["timeline_id"] for entry in entries] == ["timeline-a", "timeline-b"]


def test_storage_aware_memory_uses_highest_existing_record_id() -> None:
    storage = InMemoryStorageBackend()
    storage.save_json("run-gap/records/00000000", {"step": 0})
    storage.save_json("run-gap/records/00000002", {"step": 2})

    memory = StorageAwareExperimentMemory(storage, prefix="run-gap")
    memory.append({"step": 3})

    assert storage.load_json("run-gap/records/00000002") == {"step": 2}
    assert storage.load_json("run-gap/records/00000003") == {"step": 3}
    assert [record["step"] for record in memory.records()] == [0, 2, 3]

    reloaded = StorageAwareExperimentMemory(storage, prefix="run-gap")
    reloaded.append({"step": 4})
    assert storage.load_json("run-gap/records/00000004") == {"step": 4}
    assert [record["step"] for record in reloaded.records()] == [0, 2, 3, 4]


def test_storage_aware_memory_does_not_advance_after_failed_persistence() -> None:
    class _FailingStorage(InMemoryStorageBackend):
        fail_writes = False

        def save(self, key: str, data: bytes) -> str:
            if self.fail_writes:
                raise OSError("simulated storage outage")
            return super().save(key, data)

    storage = _FailingStorage()
    storage.save_json("run-failure/records/00000000", {"step": 0})
    storage.save_json("run-failure/records/00000002", {"step": 2})
    memory = StorageAwareExperimentMemory(storage, prefix="run-failure")
    storage.fail_writes = True

    with pytest.raises(OSError, match="simulated storage outage"):
        memory.append({"step": 3})

    assert memory._counter == 3
    assert [record["step"] for record in memory.records()] == [0, 2]
    assert storage.load_json("run-failure/records/00000002") == {"step": 2}

    storage.fail_writes = False
    memory.append({"step": 3})
    assert storage.load_json("run-failure/records/00000003") == {"step": 3}
    assert [record["step"] for record in memory.records()] == [0, 2, 3]


def test_storage_aware_save_graph_to_backend() -> None:
    storage = InMemoryStorageBackend()
    memory = StorageAwareExperimentMemory(storage, prefix="run-b")
    memory.append({"experiment": "e", "metrics": {"loss": 0.2}, "tags": {}, "step": 1})
    marker = memory.save_graph()
    assert marker == "storage://run-b/graph"
    assert storage.exists("run-b/graph")
    loaded = memory.load_graph()
    assert "nodes" in loaded.to_dict() or hasattr(loaded, "to_dict")


def test_orchestrator_publishes_governance_and_halt_topics() -> None:
    orch = AgentOrchestrator(
        intervention_policy=InterventionPolicy.learning_rate(max_calls=3, cooldown_steps=2),
        intervention_tracker=InterventionTracker(counts={"adjust_learning_rate": 1}, last_steps={"adjust_learning_rate": 4}),
    )
    state = TrainingState(step=5, status="running", metrics={"loss": 1.0})
    mutations = type(
        "M",
        (),
        {
            "state": state,
            "set_learning_rate": lambda self, value: None,
            "learning_rate": lambda self: 0.1,
        },
    )()
    services = AgentRuntimeServices(
        graph=Graph(),
        state=state,
        goal=Goal(primary_metric="loss", direction="min", max_steps=10),
        event_log=EventLog(),
        mutations=mutations,  # type: ignore[arg-type]
        rollback_guard=RollbackGuard(policy=None, pending=[]),
        learning_rate=lambda: 0.1,
    )
    orch._publish_shared_pass([], services)
    assert SharedTopic.GOVERNANCE in state.diagnostics["agent_shared"]
    assert SharedTopic.HALT_INTENT in state.diagnostics["agent_shared"]
    gov = read_governance(services.shared)
    assert gov is not None
    assert gov.action_counts["adjust_learning_rate"] == 1
    assert gov.action_budgets["adjust_learning_rate"]["remaining"] == 2
    halt = read_halt_intent(services.shared)
    assert halt is not None
    assert halt.should_stop is False

    state.status = "max_steps_reached"
    orch._publish_shared_pass([], services)
    halt2 = read_halt_intent(services.shared)
    assert halt2 is not None and halt2.should_stop is True


def test_save_manifest_mirrors_to_storage(tmp_path: Path) -> None:
    storage = InMemoryStorageBackend()

    class _Mini(_RuntimeCore):
        pass

    runtime = object.__new__(_Mini)
    runtime.artifact_dir = tmp_path / "artifacts"
    runtime.experiment_name = "exp-x"
    runtime.event_log = EventLog()
    runtime.graph = Graph()
    runtime.checkpoint_manager = type("CM", (), {"storage": storage})()
    runtime.artifact_manifest = lambda: {"experiment": "exp-x", "ok": True}  # type: ignore[method-assign]
    path = _RuntimeCore.save_manifest(runtime)
    assert path is not None and path.exists()
    assert storage.exists("exp-x/manifest")
    assert storage.load_json("exp-x/manifest")["ok"] is True
    node = runtime.graph.get("artifact_manifest")
    assert node.config["storage_key"] == "exp-x/manifest"
