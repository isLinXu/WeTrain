from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from wetrain import (
    ExperimentMemory,
    Graph,
    GraphNode,
    MemoryRecord,
)
from wetrain.core.state import TrainingState
from wetrain.memory.outcome import MutationOutcome
from wetrain.memory.retrieval import ContextualMemoryRetriever
from wetrain.memory.task_profile import TaskProfile
from wetrain.ops.meta_search import BayesianSearchStrategy
from wetrain.ops.search import SearchSpace
from wetrain.orchestration.composer import AgentComposer


def _graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1, "name": "sgd"}))


def _state() -> TrainingState:
    state = TrainingState(step=3, metrics={"loss": 1.0}, learning_rate=0.1, status="running")
    for step, loss in ((1, 1.2), (2, 1.1), (3, 1.0)):
        state.step = step
        state.metrics["loss"] = loss
        state.record_history()
    state.step = 3
    state.metrics["loss"] = 1.0
    return state


def test_memory_retrieval_deduplicates_outcomes_and_builds_graph_index(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "records.jsonl")
    outcome = MutationOutcome(
        action="adjust_learning_rate",
        agent_name="history-agent",
        applied_step=3,
        evaluated_step=5,
        metric_before=1.0,
        metric_after=0.7,
        trend_before=-0.1,
        trend_after=-0.15,
        causal_effect=0.05,
        confidence=0.9,
        category="improved",
        context={
            "progress": 0.003,
            "learning_rate": 0.1,
            "metric": 1.0,
            "metric_trend": -0.1,
            "metric_mean": 1.1,
            "graph_node_count": 1.0,
            "evaluated_progress": 0.005,
        },
    ).to_dict()
    for step in (5, 6):
        memory.append(
            MemoryRecord(
                experiment="history",
                step=step,
                metrics={"loss": 0.7},
                optimization={},
                representation={},
                runtime={},
                data={},
                diagnostics={"mutation_outcomes": [outcome]},
                graph={"optimizer": {"kind": "optimizer", "config": {}}},
            )
        )

    assert len(memory.outcomes()) == 1
    similar = ContextualMemoryRetriever(memory).retrieve_similar(_state(), _graph())
    assert [item.agent_name for item in similar] == ["history-agent"]
    assert similar[0].similarity is not None
    graph = memory.graph()
    assert graph.node_ids("outcome")
    assert graph.find_edges("produced_outcome")


def test_composer_prefers_agent_with_better_historical_reward(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "records.jsonl")
    outcomes = [
        MutationOutcome("good", "good-agent", 1, 2, 1, 0.8, 0, -0.2, 0.2, 1, "improved").to_dict(),
        MutationOutcome("bad", "bad-agent", 1, 2, 1, 1.2, 0, 0.2, -0.2, 1, "harmful").to_dict(),
    ]
    memory.append(
        MemoryRecord(
            experiment="compose",
            step=2,
            metrics={},
            optimization={},
            representation={},
            runtime={},
            data={},
            diagnostics={"mutation_outcomes": outcomes},
            graph={},
        )
    )
    agents = [SimpleNamespace(name="bad-agent"), SimpleNamespace(name="good-agent")]
    recommended = AgentComposer(agents).recommend(TaskProfile(), memory, top_k=1)
    assert [agent.name for agent in recommended] == ["good-agent"]


def test_composer_weights_each_outcome_by_its_own_task_profile(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "profiled-records.jsonl")
    target = TaskProfile(
        primary_metric="val_accuracy",
        direction="max",
        model_kind="vision_transformer",
        dataset_kind="image_classification",
        optimizer_name="adamw",
        scheduler_name="cosine",
        graph_kinds=("dataset", "model", "optimizer"),
        tags={"domain": "vision"},
    )
    unrelated = TaskProfile(
        primary_metric="val_accuracy",
        direction="max",
        model_kind="language_model",
        dataset_kind="token_corpus",
        optimizer_name="sgd",
        scheduler_name="constant",
        graph_kinds=("tokenizer", "decoder", "sampler"),
        tags={"domain": "language"},
    )

    def append_outcome(experiment: str, profile: TaskProfile, agent: str, effect: float) -> MutationOutcome:
        outcome = MutationOutcome(
            action="adjust_learning_rate",
            agent_name=agent,
            applied_step=1,
            evaluated_step=3,
            metric_before=0.5,
            metric_after=0.8,
            trend_before=0.0,
            trend_after=-effect,
            causal_effect=effect,
            confidence=1.0,
            category="improved",
            metric="val_accuracy",
        )
        memory.append(
            MemoryRecord(
                experiment=experiment,
                step=3,
                metrics={"val_accuracy": 0.8},
                optimization={},
                representation={},
                runtime={},
                data={},
                diagnostics={"mutation_outcomes": [outcome.to_dict()]},
                graph={},
                tags={"task_profile": profile.to_dict()},
            )
        )
        return outcome

    unrelated_outcome = append_outcome("unrelated-task", unrelated, "unrelated-agent", 0.9)
    memory.append(
        MemoryRecord(
            experiment="unrelated-task",
            step=4,
            metrics={"val_accuracy": 0.9},
            optimization={},
            representation={},
            runtime={},
            data={},
            diagnostics={"mutation_outcomes": [unrelated_outcome.to_dict()]},
            graph={},
            tags={"task_profile": target.to_dict()},
        )
    )
    append_outcome("matching-task", target, "matching-agent", 0.5)
    agents = [SimpleNamespace(name="unrelated-agent"), SimpleNamespace(name="matching-agent")]

    recommended = AgentComposer(agents).recommend(target, memory, top_k=1)

    assert [agent.name for agent in recommended] == ["matching-agent"]
    assert len(memory.outcomes_with_records()) == 2
    assert memory.outcomes_with_records()[0][1]["experiment"] == "unrelated-task"


def test_bayesian_search_strategy_never_suggests_an_observed_variant() -> None:
    strategy = BayesianSearchStrategy(SearchSpace(optimizer_lrs=[0.01, 0.1, 1.0]), n_initial=0, seed=7)
    first = strategy.suggest()
    assert first is not None
    strategy.observe(first, 1.0)
    second = strategy.suggest()
    assert second is not None
    assert second != first
    strategy.observe(second, 0.5)
    third = strategy.suggest()
    assert third is not None
    assert third != first
    assert third != second


def test_scale_invariant_progress_and_research_context_ranking(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "records.jsonl")
    outcome_near = MutationOutcome(
        action="adjust_learning_rate",
        agent_name="stage-machine-agent",
        applied_step=50,
        evaluated_step=60,
        metric_before=1.0,
        metric_after=0.6,
        trend_before=-0.01,
        trend_after=-0.05,
        causal_effect=0.04,
        confidence=0.9,
        category="improved",
        context={
            "progress": 0.5,
            "learning_rate": 0.01,
            "metric": 1.0,
            "metric_trend": -0.01,
            "metric_mean": 1.05,
            "graph_node_count": 1.0,
            "metric_cv": 0.05,
        },
    ).to_dict()
    memory.append(
        MemoryRecord(
            experiment="scale-run",
            step=60,
            metrics={"loss": 0.6},
            optimization={},
            representation={},
            runtime={"max_steps": 100},
            data={},
            diagnostics={"mutation_outcomes": [outcome_near]},
            graph={"optimizer": {"kind": "optimizer", "config": {}}},
        )
    )
    retriever = ContextualMemoryRetriever(memory)
    state_100 = _state()
    state_100.step = 50
    state_100.runtime["max_steps"] = 100
    vec_100 = retriever.encode_context(state_100, _graph())

    state_10000 = _state()
    state_10000.step = 5000
    state_10000.runtime["max_steps"] = 10000
    vec_10000 = retriever.encode_context(state_10000, _graph())

    # Both represent 50% training progress despite 100x step count difference
    assert vec_100[0] == vec_10000[0] == 0.5

    completed_runs = [SimpleNamespace(variant={"learning_rate": 0.01})]
    ctx = retriever.recommend_research_context(SimpleNamespace(primary_metric="loss"), completed_runs)
    assert len(ctx) == 1
    assert ctx[0]["agent"] == "stage-machine-agent"
    assert "reward" in ctx[0]


def test_research_context_does_not_fall_back_to_a_different_metric(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "records.jsonl")
    outcome = MutationOutcome(
        action="adjust_learning_rate",
        agent_name="loss-agent",
        applied_step=3,
        evaluated_step=5,
        metric_before=1.0,
        metric_after=0.7,
        trend_before=-0.1,
        trend_after=-0.15,
        causal_effect=0.05,
        confidence=0.9,
        category="improved",
        metric="loss",
    ).to_dict()
    memory.append(
        MemoryRecord(
            experiment="loss-run",
            step=5,
            metrics={"loss": 0.7},
            optimization={},
            representation={},
            runtime={},
            data={},
            diagnostics={"mutation_outcomes": [outcome]},
            graph={},
        )
    )

    retriever = ContextualMemoryRetriever(memory)

    assert retriever.recommend_research_context(
        SimpleNamespace(primary_metric="accuracy"), [],
    ) == []
    assert retriever.recommend_research_context(
        SimpleNamespace(primary_metric="loss"), [],
    )[0]["agent"] == "loss-agent"
    assert retriever.recommend_research_context(
        SimpleNamespace(primary_metric="loss"), [], top_k=0,
    ) == []
