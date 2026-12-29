"""Dependency-free TPE-style hyperparameter search for finite search spaces."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from .search import SearchResult, SearchRunResult, SearchSpace, apply_variant
from .specs import TorchExecutionSpec


@dataclass
class BayesianSearchStrategy:
    """Suggest untried variants using a categorical TPE-style likelihood ratio.

    WeTrain's built-in ``SearchSpace`` is finite and discrete.  A categorical
    TPE model is therefore more appropriate and lighter than pulling in a GP
    or an external optimizer.  Initial suggestions are randomized; subsequent
    ones maximize the smoothed good-versus-bad parameter likelihood ratio.
    """

    search_space: SearchSpace
    direction: str = "min"
    n_initial: int = 5
    good_fraction: float = 0.25
    seed: int | None = None
    observations: list[tuple[dict[str, Any], float]] = field(default_factory=list)
    _tried: set[tuple[tuple[str, str], ...]] = field(default_factory=set, init=False, repr=False)
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.direction not in {"min", "max"}:
            raise ValueError("BayesianSearchStrategy.direction must be 'min' or 'max'.")
        if self.n_initial < 0:
            raise ValueError("BayesianSearchStrategy.n_initial must be non-negative.")
        if not 0.0 < self.good_fraction < 1.0:
            raise ValueError("BayesianSearchStrategy.good_fraction must be in (0, 1).")
        self._rng = random.Random(self.seed)

    def suggest(self) -> dict[str, Any] | None:
        candidates = self._remaining_variants()
        if not candidates:
            return None
        if len(self.observations) < self.n_initial:
            selected = dict(self._rng.choice(candidates))
            self._tried.add(self._key(selected))
            return selected

        good, bad = self._split_observations()
        scored = [(self._tpe_score(candidate, good, bad), candidate) for candidate in candidates]
        best_score = max(score for score, _ in scored)
        best_candidates = [candidate for score, candidate in scored if math.isclose(score, best_score)]
        selected = dict(self._rng.choice(best_candidates))
        self._tried.add(self._key(selected))
        return selected

    def observe(self, variant: dict[str, Any], metric: float) -> None:
        self._tried.add(self._key(variant))
        if not math.isfinite(float(metric)):
            return
        key = self._key(variant)
        self.observations = [(seen, value) for seen, value in self.observations if self._key(seen) != key]
        self.observations.append((dict(variant), float(metric)))

    def _remaining_variants(self) -> list[dict[str, Any]]:
        return [variant for variant in self.search_space.variants() if self._key(variant) not in self._tried]

    def _split_observations(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ranked = sorted(self.observations, key=lambda item: item[1], reverse=self.direction == "max")
        cutoff = max(1, math.ceil(len(ranked) * self.good_fraction))
        return [variant for variant, _ in ranked[:cutoff]], [variant for variant, _ in ranked[cutoff:]]

    @staticmethod
    def _tpe_score(candidate: dict[str, Any], good: list[dict[str, Any]], bad: list[dict[str, Any]]) -> float:
        score = 0.0
        for key, value in candidate.items():
            good_count = sum(variant.get(key) == value for variant in good)
            bad_count = sum(variant.get(key) == value for variant in bad)
            score += math.log((good_count + 1.0) / (bad_count + 1.0))
        return score

    @staticmethod
    def _key(variant: dict[str, Any]) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((key, repr(value)) for key, value in variant.items()))


def run_bayesian_spec_search(
    spec: TorchExecutionSpec,
    search_space: SearchSpace,
    *,
    metric: str,
    direction: str = "min",
    max_runs: int | None = None,
    n_initial: int = 5,
    seed: int | None = None,
) -> SearchResult:
    """Run a bounded TPE-style search without changing legacy search behavior."""
    from .spec_runner import run_spec

    strategy = BayesianSearchStrategy(search_space, direction=direction, n_initial=n_initial, seed=seed)
    budget = len(search_space.variants()) if max_runs is None else max(0, max_runs)
    runs: list[SearchRunResult] = []
    for index in range(budget):
        variant = strategy.suggest()
        if variant is None:
            break
        label = f"bayes-{index}"
        result = run_spec(apply_variant(spec, variant, label))
        value = result.state.metric(metric)
        if value is not None:
            strategy.observe(variant, value)
        runs.append(
            SearchRunResult(
                label=label,
                variant=variant,
                result=result,
                metric=value,
                round_index=index,
                proposal_agent="bayesian-search-agent",
            )
        )
    return SearchResult(metric=metric, direction=direction, runs=runs)
