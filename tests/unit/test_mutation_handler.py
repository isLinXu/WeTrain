from __future__ import annotations

from types import SimpleNamespace

import pytest

from wetrain import (
    AgentDecision,
    Goal,
    Graph,
    GraphNode,
    InterventionPolicy,
    MutationHandler,
    Runtime,
)
from wetrain.governance.mutation_handler import MutationResult


class FakeBackend:
    def __init__(self) -> None:
        self.components = SimpleNamespace(optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]))
        self._frozen = []
        self._adapters = {}
        self.difficulty_scale = 1.0
        self.hard_sample_weight = 1.0
        self.scheduler_gamma = 1.0

    def switch_optimizer(self, optimizer_name, *, learning_rate=None, **optimizer_kwargs):
        if learning_rate is not None:
            self.components.optimizer.param_groups[0]["lr"] = learning_rate
        return optimizer_name.lower()

    def set_scheduler_gamma(self, gamma):
        self.scheduler_gamma = gamma
        return gamma

    def freeze_modules(self, module_names):
        self._frozen = [f"{name}.weight" for name in module_names]
        return list(self._frozen)

    def unfreeze_modules(self, module_names):
        unfrozen = [name for name in self._frozen if name.split(".")[0] in module_names]
        self._frozen = [name for name in self._frozen if name not in unfrozen]
        return unfrozen

    def frozen_parameter_names(self):
        return list(self._frozen)

    def trainable_parameter_count(self):
        return 10 - len(self._frozen)

    def inject_lora(self, spec):
        for name in spec.module_names:
            self._adapters[name] = {"rank": spec.rank, "alpha": spec.alpha}
        return list(spec.module_names)

    def remove_lora(self, module_names):
        removed = [name for name in module_names if name in self._adapters]
        for name in removed:
            self._adapters.pop(name, None)
        return removed

    def active_adapters(self):
        return dict(self._adapters)

    def adapter_parameter_count(self):
        return 4 * len(self._adapters)

    def set_difficulty_scale(self, difficulty_scale):
        self.difficulty_scale = difficulty_scale
        return difficulty_scale

    def set_hard_sample_weight(self, weight):
        self.hard_sample_weight = weight
        return weight


def graph() -> Graph:
    return (
        Graph()
        .add_node(GraphNode(name="optimizer", kind="optimizer", config={"name": "sgd", "learning_rate": 0.1}))
        .add_node(GraphNode(name="torch_model", kind="model", config={}))
        .add_node(GraphNode(name="torch_dataset", kind="dataset", config={}))
    )


def test_set_learning_rate_syncs_backend_graph_state() -> None:
    backend = FakeBackend()
    runtime_graph = graph()
    handler = MutationHandler(runtime_graph, Runtime(step_fn=lambda ctx: {}, graph=runtime_graph, goal=Goal()).state, backend)

    handler.set_learning_rate(0.025)

    assert backend.components.optimizer.param_groups[0]["lr"] == 0.025
    assert runtime_graph.get("optimizer").config["learning_rate"] == 0.025
    assert handler.state.learning_rate == 0.025
    assert handler.state.optimization["learning_rate"] == 0.025
    assert isinstance(handler.last_result, MutationResult)
    assert handler.last_result.action == "set_learning_rate"


def test_learning_rate_floor_applies_to_direct_and_optimizer_switch_mutations() -> None:
    backend = FakeBackend()
    runtime_graph = graph()
    runtime_graph.mutate_node("optimizer", min_lr=0.05)
    runtime = Runtime(step_fn=lambda ctx: {}, graph=runtime_graph, goal=Goal(), backend=backend)

    runtime.set_learning_rate(0.001)
    assert runtime.state.learning_rate == 0.05
    assert backend.components.optimizer.param_groups[0]["lr"] == 0.05

    runtime.switch_optimizer("adam", learning_rate=0.001)
    assert runtime.state.learning_rate == 0.05
    assert backend.components.optimizer.param_groups[0]["lr"] == 0.05


def test_learning_rate_rejects_non_finite_values() -> None:
    handler = MutationHandler(graph(), Runtime(step_fn=lambda ctx: {}, graph=graph(), goal=Goal()).state)
    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="learning_rate must be a finite number"):
            handler.set_learning_rate(value)


def test_data_weights_reject_nonempty_zero_sum_before_mutation() -> None:
    runtime_graph = graph()
    runtime = Runtime(step_fn=lambda ctx: {}, graph=runtime_graph, goal=Goal())

    with pytest.raises(ValueError, match="at least one positive value"):
        runtime.mutations.set_data_weights({"general": 0.0, "hard": 0.0})

    assert "data_weights" not in runtime.state.data
    assert "data_weights" not in runtime_graph.get("torch_dataset").config


def test_freeze_modules_syncs_model_optimizer_and_state() -> None:
    backend = FakeBackend()
    runtime_graph = graph()
    runtime = Runtime(step_fn=lambda ctx: {}, graph=runtime_graph, goal=Goal(), backend=backend)

    frozen = runtime.freeze_modules(["encoder"])

    assert frozen == ["encoder.weight"]
    assert runtime_graph.get("torch_model").config["frozen_modules"] == ["encoder.weight"]
    assert runtime_graph.get("optimizer").config["trainable_parameter_count"] == 9
    assert runtime.state.metrics["trainable_parameter_count"] == 9.0
    assert runtime.state.diagnostics["frozen_parameter_names"] == ["encoder.weight"]
    assert runtime.mutations.last_result is not None
    assert runtime.mutations.last_result.action == "freeze_modules"


def test_adapter_and_data_mutations_sync_all_layers() -> None:
    backend = FakeBackend()
    runtime_graph = graph()
    runtime = Runtime(step_fn=lambda ctx: {}, graph=runtime_graph, goal=Goal(), backend=backend)

    injected = runtime.inject_adapters(["head"], rank=3, alpha=2.0)
    difficulty = runtime.set_data_curriculum(difficulty_scale=1.5)
    hard_weight = runtime.set_hard_sample_weight(2.5)

    assert injected == ["head"]
    assert runtime_graph.get("torch_model").config["active_adapters"] == {"head": {"rank": 3, "alpha": 2.0}}
    assert runtime_graph.get("optimizer").config["adapter_parameter_count"] == 4
    assert runtime.state.metrics["adapter_parameter_count"] == 4.0
    assert runtime.state.runtime["active_adapter_count"] == 1.0
    assert difficulty == 1.5
    assert hard_weight == 2.5
    assert runtime_graph.get("torch_dataset").config["difficulty_scale"] == 1.5
    assert runtime_graph.get("torch_dataset").config["hard_sample_weight"] == 2.5
    assert runtime.state.data["difficulty_scale"] == 1.5
    assert runtime.state.data["hard_sample_weight"] == 2.5


@pytest.mark.parametrize("invalid, message", [(float("nan"), "finite"), (float("inf"), "finite"), (-0.1, "non-negative")])
@pytest.mark.parametrize(
    "mutation_name",
    ["set_scheduler_gamma", "set_data_curriculum", "set_hard_sample_weight"],
)
def test_invalid_scalar_controls_are_rejected_before_backend_or_state_mutation(invalid, message, mutation_name):
    backend = FakeBackend()
    runtime_graph = graph()
    state = Runtime(step_fn=lambda ctx: {}, graph=runtime_graph, goal=Goal(), backend=backend).state
    handler = MutationHandler(runtime_graph, state, backend)
    initial_data = dict(state.data)
    initial_optimization = dict(state.optimization)

    with pytest.raises(ValueError, match=message):
        if mutation_name == "set_scheduler_gamma":
            handler.set_scheduler_gamma(invalid)
        elif mutation_name == "set_data_curriculum":
            handler.set_data_curriculum(difficulty_scale=invalid)
        else:
            handler.set_hard_sample_weight(invalid)

    assert backend.scheduler_gamma == 1.0
    assert backend.difficulty_scale == 1.0
    assert backend.hard_sample_weight == 1.0
    assert state.data == initial_data
    assert state.optimization == initial_optimization
    assert handler.last_result is None


@pytest.mark.parametrize(
    "mutation_name",
    ["set_scheduler_gamma", "set_data_curriculum", "set_hard_sample_weight"],
)
def test_backend_cannot_return_an_invalid_scalar_into_training_state(mutation_name):
    backend = FakeBackend()
    runtime_graph = graph()
    state = Runtime(step_fn=lambda ctx: {}, graph=runtime_graph, goal=Goal(), backend=backend).state
    handler = MutationHandler(runtime_graph, state, backend)
    def invalid_setter(_value):
        return float("nan")

    if mutation_name == "set_scheduler_gamma":
        backend.set_scheduler_gamma = invalid_setter
    elif mutation_name == "set_data_curriculum":
        backend.set_difficulty_scale = invalid_setter
    else:
        backend.set_hard_sample_weight = invalid_setter

    with pytest.raises(ValueError, match="finite numeric scalar"):
        if mutation_name == "set_scheduler_gamma":
            handler.set_scheduler_gamma(0.5)
        elif mutation_name == "set_data_curriculum":
            handler.set_data_curriculum(difficulty_scale=0.5)
        else:
            handler.set_hard_sample_weight(0.5)

    assert "scheduler_gamma" not in state.optimization
    assert "difficulty_scale" not in state.data
    assert "hard_sample_weight" not in state.data
    assert handler.last_result is None


def test_runtime_passes_limited_mutation_provider_to_agents() -> None:
    class ProviderCheckingAgent:
        name = "provider-checking-agent"

        def __init__(self) -> None:
            self.provider_type = ""
            self.saw_full_runtime_api = True

        def observe(self, state):
            return None

        def decide(self, graph, state):
            return AgentDecision(
                action="adjust_learning_rate",
                reason="check provider boundary",
                payload={"learning_rate": 0.02},
            )

        def apply(self, graph, mutations, decision):
            self.provider_type = type(mutations).__name__
            self.saw_full_runtime_api = hasattr(mutations, "save_checkpoint")
            mutations.set_learning_rate(decision.payload["learning_rate"])
            mutations.set_diagnostic("provider_goal_metric", mutations.goal.primary_metric)

    agent = ProviderCheckingAgent()
    runtime_graph = graph()

    result = Runtime(
        step_fn=lambda ctx: {"metrics": {"loss": 1.0}},
        graph=runtime_graph,
        goal=Goal(primary_metric="loss", target=0.0, max_steps=1),
        intervention_policy=InterventionPolicy.learning_rate(max_calls=1),
    ).run(agents=[agent])

    assert agent.provider_type == "AgentMutationView"
    assert agent.saw_full_runtime_api is False
    assert result.graph.get("optimizer").config["learning_rate"] == 0.02
    assert result.state.query("provider_goal_metric") == "loss"
