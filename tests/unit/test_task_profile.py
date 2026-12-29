from __future__ import annotations

import json

from wetrain import ExperimentMemory, GenericTrainingBridge, Goal, Graph, GraphEdge, GraphNode
from wetrain.memory.task_profile import TaskProfile


def _composite_graph(*, reverse: bool = False) -> Graph:
    nodes = [
        GraphNode("generator", "model", {"type": "generator"}),
        GraphNode("discriminator", "model", {"type": "discriminator"}),
        GraphNode("real_images", "dataset", {"type": "paired_images"}),
        GraphNode("captions", "dataset", {"type": "text_corpus"}),
        GraphNode("generator_optimizer", "optimizer", {"name": "adam", "scheduler": {"name": "cosine"}}),
        GraphNode("discriminator_optimizer", "optimizer", {"name": "adam", "scheduler": "linear"}),
    ]
    if reverse:
        nodes.reverse()
    graph = Graph()
    for node in nodes:
        graph.add_node(node)
    return graph


def _single_graph() -> Graph:
    return (
        Graph()
        .add_node(GraphNode("generator", "model", {"type": "generator"}))
        .add_node(GraphNode("real_images", "dataset", {"type": "paired_images"}))
        .add_node(GraphNode("optimizer", "optimizer", {"name": "adam", "scheduler": "cosine"}))
    )


def _connected_composite_graph(*, route_to: str, reverse_edges: bool = False) -> Graph:
    graph = _composite_graph(reverse=reverse_edges)
    edges = [
        GraphEdge("real_images", route_to, "feeds"),
        GraphEdge("captions", route_to, "conditions"),
        GraphEdge("generator", "discriminator", "adversarially_trains"),
    ]
    if reverse_edges:
        edges.reverse()
    for edge in edges:
        graph.add_edge(edge)
    return graph


def test_task_profile_preserves_composite_components_and_is_order_independent() -> None:
    goal = Goal(primary_metric="loss", direction="min")

    profile = TaskProfile.from_graph_and_goal(_composite_graph(), goal)
    reverse_profile = TaskProfile.from_graph_and_goal(_composite_graph(reverse=True), goal)

    assert profile == reverse_profile
    assert profile.model_kinds == ("discriminator", "generator")
    assert profile.dataset_kinds == ("paired_images", "text_corpus")
    assert profile.optimizer_names == ("adam", "adam")
    assert profile.scheduler_names == ("cosine", "linear")
    assert profile.model_kind == "discriminator"
    assert profile.optimizer_name == "adam"
    assert TaskProfile.from_dict(profile.to_dict()) == profile
    json.dumps(profile.to_dict())


def test_task_profile_similarity_accounts_for_composite_component_multiplicity() -> None:
    goal = Goal(primary_metric="loss", direction="min")
    composite = TaskProfile.from_graph_and_goal(_composite_graph(), goal)
    single = TaskProfile.from_graph_and_goal(_single_graph(), goal)

    assert composite.similarity(composite) == 1.0
    assert 0.0 < composite.similarity(single) < 1.0
    assert composite.similarity(single) == single.similarity(composite)


def test_task_profile_similarity_distinguishes_rewired_training_graphs() -> None:
    goal = Goal(primary_metric="loss", direction="min")
    generator_input = TaskProfile.from_graph_and_goal(_connected_composite_graph(route_to="generator"), goal)
    reordered = TaskProfile.from_graph_and_goal(
        _connected_composite_graph(route_to="generator", reverse_edges=True), goal
    )
    discriminator_input = TaskProfile.from_graph_and_goal(_connected_composite_graph(route_to="discriminator"), goal)

    assert generator_input == reordered
    assert len(generator_input.graph_edges or ()) == 3
    assert generator_input.similarity(discriminator_input) < 1.0


def test_task_profile_similarity_uses_backend_identity_when_both_are_known() -> None:
    goal = Goal(primary_metric="loss", direction="min")
    hf = TaskProfile.from_graph_and_goal(_single_graph(), goal, backend_name="huggingface")
    keras = TaskProfile.from_graph_and_goal(_single_graph(), goal, backend_name="keras3")
    legacy = TaskProfile.from_graph_and_goal(_single_graph(), goal)

    assert hf.similarity(hf) == 1.0
    assert hf.similarity(keras) < 1.0
    assert hf.similarity(legacy) == 1.0


def test_runtime_memory_persists_specific_backend_identity(tmp_path) -> None:
    memory = ExperimentMemory(tmp_path / "backend-profile.jsonl")
    bridge = GenericTrainingBridge(
        experiment_name="backend-profile",
        graph=_single_graph(),
        goal=Goal(),
        memory=memory,
    )
    bridge.state.diagnostics["backend_capabilities"] = {
        "schema_version": 2,
        "name": "huggingface",
    }

    bridge.persist_memory()

    stored = memory.records()[0]
    profile = TaskProfile.from_dict(stored["tags"]["task_profile"])
    assert profile.backend_name == "huggingface"

    bridge.state.diagnostics["backend_capabilities"]["name"] = "foreign"
    bridge.persist_memory()
    generic = TaskProfile.from_dict(memory.records()[1]["tags"]["task_profile"])
    assert generic.backend_name is None
    memory.close()


def test_task_profile_reads_legacy_singular_payloads() -> None:
    goal = Goal(primary_metric="loss", direction="min")
    current = TaskProfile.from_graph_and_goal(_single_graph(), goal)
    legacy_payload = current.to_dict()
    for field in (
        "model_kinds",
        "dataset_kinds",
        "optimizer_names",
        "scheduler_names",
        "graph_edges",
        "backend_name",
    ):
        legacy_payload.pop(field)

    legacy = TaskProfile.from_dict(legacy_payload)

    assert legacy.model_kinds == ()
    assert legacy.model_kind == current.model_kind
    assert legacy.similarity(current) == 1.0
