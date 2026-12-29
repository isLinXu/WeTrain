from __future__ import annotations

import json

from wetrain import (
    AutoResearchLoop,
    MemoryGuidedProposalGenerator,
    ResearchContext,
    ResearchProposal,
    ResearchQuestion,
    make_grid_research_proposals,
    research_report_from_search_result,
)
from wetrain.cli import main
from wetrain.core.events import EventLog
from wetrain.core.graph import Graph, GraphNode
from wetrain.core.runtime_types import RuntimeResult
from wetrain.core.state import TrainingState
from wetrain.ops.search import SearchResult, SearchRunResult


def test_auto_research_loop_runs_grid_and_adaptive_round(tmp_path) -> None:
    question = ResearchQuestion(
        text="Which learning rate is closest to the local optimum?",
        primary_metric="loss",
        direction="min",
        target=0.02,
    )
    proposals = make_grid_research_proposals(
        {"learning_rate": [0.2, 0.1]},
        hypothesis="Learning rate controls convergence quality.",
        id_prefix="lr",
    )

    def runner(proposal: ResearchProposal):
        lr = float(proposal.variant["learning_rate"])
        return {
            "metric": abs(lr - 0.05),
            "status": "max_steps_reached",
            "metadata": {"lr": lr},
        }

    def propose_next(context: ResearchContext):
        assert context.best_run is not None
        return [
            ResearchProposal.from_variant(
                proposal_id="lr-refined",
                variant={"learning_rate": 0.05},
                hypothesis="The midpoint learning rate should improve the local search.",
                priority=0.9,
            )
        ]

    report = AutoResearchLoop(
        name="unit-research",
        question=question,
        initial_proposals=proposals,
        proposal_generator=propose_next,
        runner=runner,
        max_rounds=2,
        output_dir=tmp_path,
    ).run()

    assert report.passed is True
    assert report.rounds_completed == 2
    assert report.best_run is not None
    assert report.best_run.proposal_id == "lr-refined"
    assert report.finding.best_metric == 0.0
    assert report.report_path == tmp_path / "research-report.json"
    assert report.graph_path == tmp_path / "research-graph.json"
    assert report.report_path.exists()
    assert report.graph_path.exists()

    graph = report.memory_graph()
    assert "research_question" in {node.kind for node in graph.nodes}
    assert "selected_best" in {edge.relation for edge in graph.edges}


def test_auto_research_loop_injects_memory_context_and_converges() -> None:
    seen: list[list[dict[str, object]]] = []

    class Retriever:
        def recommend_research_context(self, question, runs):  # noqa: ANN001
            return [{"action": "adjust_learning_rate", "effect": 0.1}]

    question = ResearchQuestion(text="converge", primary_metric="loss")
    initial = ResearchProposal.from_variant(proposal_id="a", variant={"x": 1}, hypothesis="initial")

    def generator(context: ResearchContext):
        seen.append(context.similar_experiments)
        return [
            ResearchProposal.from_variant(
                proposal_id=f"round-{context.round_index}",
                variant={"x": context.round_index + 2},
                hypothesis="refine",
            )
        ]

    loop = AutoResearchLoop(
        question=question,
        initial_proposals=[initial],
        proposal_generator=generator,
        runner=lambda proposal: {"metric": 1.0, "status": "completed"},
        max_rounds=5,
        convergence_patience=2,
        min_improvement_ratio=0.01,
        memory_retriever=Retriever(),
    )
    report = loop.run()
    assert report.rounds_completed == 3
    assert seen[0] == [{"action": "adjust_learning_rate", "effect": 0.1}]


def test_auto_research_loop_coerces_runtime_result() -> None:
    question = ResearchQuestion(text="Can RuntimeResult be evaluated?", primary_metric="loss")
    proposal = ResearchProposal.from_variant(
        proposal_id="runtime-proposal",
        variant={"learning_rate": 0.1},
        hypothesis="RuntimeResult carries the primary metric.",
    )

    def runner(proposal: ResearchProposal):
        state = TrainingState()
        state.status = "max_steps_reached"
        state.metrics["loss"] = 0.123
        state.best_metric = 0.123
        graph = Graph().add_node(GraphNode("artifact_manifest", "artifact", {"path": "/tmp/manifest.json"}))
        return RuntimeResult(state=state, graph=graph, events=EventLog())

    report = AutoResearchLoop(question=question, initial_proposals=[proposal], runner=runner).run()

    assert report.passed is True
    assert report.best_run is not None
    assert report.best_run.metric == 0.123
    assert report.best_run.artifact_manifest == "/tmp/manifest.json"


def test_auto_research_loop_can_rank_by_best_metric() -> None:
    question = ResearchQuestion(
        text="Which candidate has the best in-run metric?",
        primary_metric="loss",
        direction="min",
        selection_metric="best_metric",
        target=0.1,
    )
    proposals = [
        ResearchProposal.from_variant(
            proposal_id="good-final",
            variant={"x": 1},
            hypothesis="Good final metric but worse best metric.",
        ),
        ResearchProposal.from_variant(
            proposal_id="good-best",
            variant={"x": 2},
            hypothesis="Worse final metric but better best metric.",
        ),
    ]

    def runner(proposal: ResearchProposal):
        if proposal.id == "good-final":
            return {"metric": 0.2, "best_metric": 0.15, "status": "max_steps_reached"}
        return {"metric": 0.3, "best_metric": 0.05, "status": "max_steps_reached"}

    report = AutoResearchLoop(question=question, initial_proposals=proposals, runner=runner).run()

    assert report.best_run is not None
    assert report.best_run.proposal_id == "good-best"
    assert report.finding.best_metric == 0.05
    payload = report.to_dict()
    assert payload["summary"]["selection_metric"] == "best_metric"
    assert payload["summary"]["best_selection_value"] == 0.05
    assert payload["summary"]["target_reached"] is True


def test_research_report_from_search_result_selects_best() -> None:
    question = ResearchQuestion(text="Which search variant is best?", primary_metric="loss")

    def runtime(metric: float) -> RuntimeResult:
        state = TrainingState()
        state.status = "max_steps_reached"
        state.metrics["loss"] = metric
        state.best_metric = metric
        return RuntimeResult(state=state, graph=Graph(), events=EventLog())

    search = SearchResult(
        metric="loss",
        direction="min",
        runs=[
            SearchRunResult(label="a", variant={"optimizer.lr": 0.1}, result=runtime(0.4), metric=0.4),
            SearchRunResult(label="b", variant={"optimizer.lr": 0.01}, result=runtime(0.2), metric=0.2),
        ],
    )

    report = research_report_from_search_result(question, search, name="converted-search")

    assert report.passed is True
    assert report.best_run is not None
    assert report.best_run.proposal_id == "b"
    assert report.finding.best_metric == 0.2


def test_cli_research_run_loads_factory(tmp_path, capsys) -> None:
    module_path = tmp_path / "research_factory.py"
    module_path.write_text(
        """
from wetrain import AutoResearchLoop, ResearchProposal, ResearchQuestion

def build():
    question = ResearchQuestion("Which candidate minimizes loss?", primary_metric="loss")
    proposals = [
        ResearchProposal.from_variant(
            proposal_id="candidate-a",
            variant={"x": 1.0},
            hypothesis="Candidate A is close to the optimum.",
        ),
        ResearchProposal.from_variant(
            proposal_id="candidate-b",
            variant={"x": 0.0},
            hypothesis="Candidate B is exactly optimal.",
        ),
    ]

    def runner(proposal):
        return {"metric": abs(float(proposal.variant["x"])), "status": "max_steps_reached"}

    return AutoResearchLoop(question=question, initial_proposals=proposals, runner=runner)
""",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "research",
            "run",
            "--factory",
            f"{module_path}:build",
            "--root",
            str(tmp_path),
            "--name",
            "cli-research",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["passed"] is True
    assert payload["best_run"]["proposal_id"] == "candidate-b"
    assert payload["report_path"] == str(tmp_path / "cli-research" / "research-report.json")
    assert payload["graph_path"] == str(tmp_path / "cli-research" / "research-graph.json")


def test_memory_guided_proposal_generator_stabilizes_after_rollbacks() -> None:
    question = ResearchQuestion(text="Stabilize unstable training", primary_metric="loss", direction="min")
    initial = [
        ResearchProposal.from_variant(
            proposal_id="r0-unstable",
            variant={"learning_rate": 0.2, "patience": 2, "reduce_factor": 0.3},
            hypothesis="Initial unstable trial",
        )
    ]

    def runner(proposal: ResearchProposal):
        lr = float(proposal.variant["learning_rate"])
        state = TrainingState()
        state.status = "max_steps_reached"
        state.metrics["loss"] = abs(lr - 0.1)
        state.best_metric = abs(lr - 0.1)
        if lr >= 0.2:
            state.diagnostics["mutation_outcomes"] = [
                {"category": "harmful", "rolled_back": True, "causal_effect": -0.5}
            ]
        else:
            state.diagnostics["mutation_outcomes"] = [
                {"category": "improved", "rolled_back": False, "causal_effect": 0.3}
            ]
        return RuntimeResult(state=state, graph=Graph(), events=EventLog())

    report = AutoResearchLoop(
        question=question,
        initial_proposals=initial,
        proposal_generator=MemoryGuidedProposalGenerator(),
        runner=runner,
        max_rounds=2,
        stop_on_target=False,
    ).run()

    assert report.rounds_completed == 2
    stabilize_runs = [r for r in report.runs if "stabilize" in r.proposal_id]
    assert len(stabilize_runs) == 1
    assert stabilize_runs[0].variant["learning_rate"] < 0.2
    assert stabilize_runs[0].variant["patience"] > 2


def test_rsi_loop_carries_policy_knobs_into_next_round_proposals() -> None:
    question = ResearchQuestion(
        text="carry learned knobs forward",
        primary_metric="loss",
        direction="min",
        target=0.0,
        selection_metric="best_metric",
    )
    initial = [
        ResearchProposal.from_variant(
            proposal_id="r0-base",
            variant={"learning_rate": 0.2, "patience": 2, "reduce_factor": 0.3},
            hypothesis="seed",
        )
    ]

    def runner(proposal: ResearchProposal):
        lr = float(proposal.variant["learning_rate"])
        state = TrainingState()
        state.status = "max_steps_reached"
        state.metrics["loss"] = abs(lr - 0.1)
        state.best_metric = abs(lr - 0.1)
        state.diagnostics["mutation_outcomes"] = [
            {"category": "improved", "rolled_back": False, "causal_effect": 0.3}
        ]
        state.diagnostics["policy_knobs"] = {
            "lr-agent": {"patience": 6, "reduce_factor": 0.15}
        }
        return RuntimeResult(state=state, graph=Graph(), events=EventLog())

    report = AutoResearchLoop(
        question=question,
        initial_proposals=initial,
        proposal_generator=MemoryGuidedProposalGenerator(),
        runner=runner,
        max_rounds=2,
        stop_on_target=False,
    ).run()

    assert report.rounds_completed == 2
    assert all(run.metadata.get("policy_knobs") for run in report.runs)
    knobbed = [r for r in report.runs if r.round_index == 1]
    assert knobbed, "expected round-1 proposals"
    exploit_runs = [r for r in knobbed if "exploit" in r.proposal_id or "stabilize" in r.proposal_id]
    assert any(run.variant["patience"] != 2 for run in exploit_runs)
