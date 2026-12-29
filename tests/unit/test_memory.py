from __future__ import annotations

from pathlib import Path

import pytest

from wetrain import Experiment, ExperimentMemory, MemoryAgent, MemoryRecord, MutationOutcome
from wetrain.memory.retrieval import ContextualMemoryRetriever


def record(step: int) -> MemoryRecord:
    return MemoryRecord(
        experiment="async-memory-test",
        step=step,
        metrics={"loss": float(step)},
        optimization={},
        representation={},
        runtime={},
        data={},
        diagnostics={},
        graph={},
        tags={"status": "running"},
    )


def test_async_memory_flushes_before_records(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "records.jsonl", async_writes=True)

    for step in range(1, 6):
        memory.append(record(step))

    records = memory.records()
    memory.close()

    assert [item["step"] for item in records] == [1, 2, 3, 4, 5]
    assert len((tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()) == 5


def test_async_memory_close_is_idempotent_and_rejects_late_appends(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "records.jsonl", async_writes=True)
    memory.append(record(1))

    memory.close()
    memory.close()

    with pytest.raises(ValueError, match="closed"):
        memory.append(record(2))


def test_records_cache_reads_only_appended_jsonl_bytes(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "records.jsonl")
    memory.append(record(1))

    first_read = memory.records()
    offset_after_first_read = memory._records_offset
    memory.append(record(2))
    second_read = memory.records()

    assert [item["step"] for item in first_read] == [1]
    assert [item["step"] for item in second_read] == [1, 2]
    assert memory._records_offset > offset_after_first_read


def test_records_retries_a_partial_jsonl_tail_with_the_same_reader(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    first_line = b'{"step": 1}\n'
    second_line = b'{"step": 2}\n'
    path.write_bytes(first_line + second_line[:8])
    memory = ExperimentMemory(path)

    assert memory.records() == [{"step": 1}]
    assert memory._records_offset == len(first_line)

    with path.open("ab") as handle:
        handle.write(second_line[8:])

    assert memory.records() == [{"step": 1}, {"step": 2}]
    assert memory._records_offset == path.stat().st_size


def test_records_do_not_commit_cache_or_offset_after_malformed_complete_line(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    first_line = b'{"step": 1}\n'
    malformed = b'{"step": }\n'
    path.write_bytes(first_line + malformed)
    memory = ExperimentMemory(path)

    with pytest.raises(ValueError):
        memory.records()

    assert memory._records_cache == []
    assert memory._records_offset == 0

    path.write_bytes(first_line + b'{"step": 2}\n')
    assert memory.records() == [{"step": 1}, {"step": 2}]


def test_records_cache_resets_when_file_shrinks(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "records.jsonl")
    memory.append(record(1))
    memory.append(record(2))
    assert [item["step"] for item in memory.records()] == [1, 2]

    (tmp_path / "records.jsonl").write_text("", encoding="utf-8")
    memory.append(record(3))

    assert [item["step"] for item in memory.records()] == [3]


def test_records_cache_resets_when_file_is_rotated(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    memory = ExperimentMemory(path)
    memory.append(record(1))
    assert [item["step"] for item in memory.records()] == [1]

    replacement = tmp_path / "replacement.jsonl"
    replacement_memory = ExperimentMemory(replacement)
    replacement_memory.append(record(9))
    replacement.replace(path)

    assert [item["step"] for item in memory.records()] == [9]


def test_outcomes_and_memory_graph_keep_replayed_timeline_evidence(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "timeline-records.jsonl")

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
            context={
                "progress": 0.5,
                "learning_rate": 0.1,
                "metric": 0.5,
                "metric_trend": -0.1,
                "metric_mean": 0.75,
                "graph_node_count": 3.0,
                "metric_cv": 0.1,
            },
        ).to_dict()

    def append_record(step: int, timeline_id: str, outcomes: list[dict[str, object]]) -> None:
        memory.append(
            MemoryRecord(
                experiment="replayed-run",
                step=step,
                metrics={"loss": 0.5},
                optimization={},
                representation={},
                runtime={},
                data={},
                diagnostics={"mutation_outcomes": outcomes},
                graph={},
                tags={"timeline_id": timeline_id},
            )
        )

    first_timeline_outcome = outcome(0.2, "timeline-a")
    replay_timeline_outcome = outcome(0.4, "timeline-b")
    append_record(1, "timeline-a", [first_timeline_outcome])
    append_record(2, "timeline-a", [first_timeline_outcome])
    # A restored runtime republishes old diagnostics under its new record
    # timeline; the outcome itself retains its original timeline provenance.
    append_record(1, "timeline-b", [first_timeline_outcome, replay_timeline_outcome])

    entries = memory.outcomes_with_records()
    assert len(entries) == 2
    assert [entry[0].causal_effect for entry in entries] == [0.2, 0.4]
    assert [entry[1]["step"] for entry in entries] == [1, 1]
    assert len(ContextualMemoryRetriever(memory).retrieve_similar([0.5, 0.1, 0.5, -0.1, 0.75, 3.0, 0.1])) == 2

    graph = memory.graph(experiment="replayed-run")
    step_nodes = graph.find_nodes(kind="step", step=1)
    assert len(step_nodes) == 2
    assert {node.attributes["timeline_id"] for node in step_nodes} == {"timeline-a", "timeline-b"}
    assert len(graph.find_nodes(kind="timeline")) == 2
    assert len(graph.find_edges(relation="has_timeline")) == 2
    assert len(graph.find_edges(relation="has_step", source="experiment:replayed-run:timeline:timeline-a")) == 2
    assert len(graph.find_nodes(kind="metric", name="loss")) == 3
    assert len(graph.find_nodes(kind="outcome")) == 2


def test_runtime_memory_records_the_process_local_timeline_id(tmp_path: Path) -> None:
    bridge = Experiment("timeline-persistence-test").artifacts(tmp_path).bridge()
    first_timeline = bridge.state.timeline_id
    bridge.persist_memory()

    bridge.state.advance_timeline()
    second_timeline = bridge.state.timeline_id
    bridge.persist_memory()

    records = bridge.memory.records()
    bridge.memory.close()
    assert [record["tags"]["timeline_id"] for record in records] == [first_timeline, second_timeline]


def test_runtime_closes_async_memory_after_manifest(tmp_path: Path) -> None:
    def step_fn(ctx):
        return {"metrics": {"loss": float(2 - ctx.state.step)}}

    result = (
        Experiment("async-memory-runtime-test")
        .artifacts(tmp_path)
        .model("scalar", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
        .agent(MemoryAgent())
        .runtime(step_fn)
        .run()
    )

    manifest = tmp_path / "async-memory-runtime-test" / "manifest.json"
    memory_file = tmp_path / "async-memory-runtime-test" / "memory" / "records.jsonl"

    assert result.state.status == "goal_reached"
    assert manifest.exists()
    assert len(memory_file.read_text(encoding="utf-8").splitlines()) >= 2
