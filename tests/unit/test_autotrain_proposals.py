from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from wetrain.autotrain.proposals import adaptive_lr_proposals, initial_lr_proposals
from wetrain.autotrain.types import TorchAutoTrainConfig
from wetrain.research.types import ResearchContext, ResearchQuestion, ResearchRunResult


class TestInitialLRProposals:
    def test_single_candidate(self):
        config = TorchAutoTrainConfig(candidate_learning_rates=[0.01], max_steps=1, max_rounds=1)
        proposals = initial_lr_proposals(config)
        assert len(proposals) == 1
        assert proposals[0].id == "lr-0"
        assert proposals[0].variant == {"learning_rate": 0.01}
        assert proposals[0].priority == pytest.approx(1.0)

    def test_multiple_candidates_priority_decreases(self):
        config = TorchAutoTrainConfig(
            candidate_learning_rates=[0.1, 0.03, 0.01], max_steps=1, max_rounds=1
        )
        proposals = initial_lr_proposals(config)
        assert len(proposals) == 3
        for i, p in enumerate(proposals):
            assert p.id == f"lr-{i}"
            assert p.variant == {"learning_rate": pytest.approx(config.candidate_learning_rates[i])}
            assert p.priority == pytest.approx(1.0 - i * 0.01)
            assert p.hypothesis.statement == "Learning rate controls convergence speed and stability."
            assert p.rationale == "initial AutoTrain learning-rate candidate"

    def test_float_conversion(self):
        config = TorchAutoTrainConfig(
            candidate_learning_rates=[0.05], max_steps=1, max_rounds=1
        )
        proposals = initial_lr_proposals(config)
        assert isinstance(proposals[0].variant["learning_rate"], float)


class TestAdaptiveLRProposals:
    def test_no_best_run_returns_empty(self):
        context = ResearchContext(
            question=ResearchQuestion(text="q"),
            round_index=1,
            completed_runs=[],
            best_run=None,
        )
        config = TorchAutoTrainConfig(max_steps=1, max_rounds=1)
        assert adaptive_lr_proposals(context, config) == []

    def test_best_run_without_lr_key(self):
        """If best_run.variant lacks 'learning_rate', KeyError should propagate."""
        context = ResearchContext(
            question=ResearchQuestion(text="q"),
            round_index=1,
            completed_runs=[],
            best_run=ResearchRunResult(
                proposal_id="p1", label="l", variant={}, metric=None, status="done"
            ),
        )
        config = TorchAutoTrainConfig(max_steps=1, max_rounds=1)
        with pytest.raises(KeyError):
            adaptive_lr_proposals(context, config)

    def test_zero_or_negative_lr_skipped(self):
        context = ResearchContext(
            question=ResearchQuestion(text="q"),
            round_index=2,
            completed_runs=[],
            best_run=ResearchRunResult(
                proposal_id="p1",
                label="l",
                variant={"learning_rate": 0.01},
                metric=0.5,
                status="done",
            ),
        )
        config = TorchAutoTrainConfig(
            max_steps=1, max_rounds=1, adaptive_lr_factors=(0.0, -1.0, 2.0)
        )
        proposals = adaptive_lr_proposals(context, config)
        # 0.0 and -1.0 produce next_lr <= 0, so only 2.0 survives
        assert len(proposals) == 1
        assert proposals[0].variant["learning_rate"] == pytest.approx(0.02)
        assert proposals[0].id == "lr-r2-2"
        assert proposals[0].round_index == 2

    def test_adaptive_proposals_structure(self):
        context = ResearchContext(
            question=ResearchQuestion(text="q"),
            round_index=1,
            completed_runs=[],
            best_run=ResearchRunResult(
                proposal_id="p1",
                label="l",
                variant={"learning_rate": 0.1},
                metric=0.2,
                status="done",
            ),
        )
        config = TorchAutoTrainConfig(
            max_steps=1, max_rounds=1, adaptive_lr_factors=(0.5, 1.5)
        )
        proposals = adaptive_lr_proposals(context, config)
        assert len(proposals) == 2
        assert proposals[0].id == "lr-r1-0"
        assert proposals[0].variant == {"learning_rate": pytest.approx(0.05)}
        assert proposals[0].priority == pytest.approx(0.8)
        assert proposals[1].id == "lr-r1-1"
        assert proposals[1].variant == {"learning_rate": pytest.approx(0.15)}
        assert proposals[1].priority == pytest.approx(0.79)
        for p in proposals:
            assert p.round_index == 1
            assert p.hypothesis.statement == "A local learning-rate refinement may improve the best candidate."
            assert "refine around lr=0.1 with factor=" in p.rationale
