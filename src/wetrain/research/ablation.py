"""Design one-factor paired ablations and test their stated predictions."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from math import isfinite
from statistics import mean, quantiles
from typing import Any

from .loop import AutoResearchLoop
from .types import ResearchProposal, ResearchQuestion, ResearchRunner, ResearchRunResult
from .utils import safe_float, selection_rejection, selection_value, variant_key


@dataclass
class AblationPrediction:
    """If the premise applies in 'when', changing factor to value has the expected effect."""

    premise: str
    factor: str
    value: Any
    expect: str
    when: dict[str, Any] = field(default_factory=dict)


@dataclass
class AblationStudy:
    question: ResearchQuestion
    baseline: dict[str, Any]
    factors: dict[str, list[Any]]
    conditions: dict[str, dict[str, Any]]
    seeds: Sequence[int]
    minimum_effect: float
    predictions: dict[str, AblationPrediction] = field(default_factory=dict)
    max_runs: int | None = None

    @classmethod
    def from_dict(cls, request: dict[str, Any]) -> AblationStudy:
        """Build a study from a user- or agent-authored JSON specification."""
        return cls(
            **{
                **request,
                "question": ResearchQuestion(**request["question"]),
                "predictions": {k: AblationPrediction(**v) for k, v in request.get("predictions", {}).items()},
            }
        )

    def plan(self) -> dict[str, Any]:
        """Expand a request before collecting observations. Controls are shared across contrasts."""
        threshold = safe_float(self.minimum_effect)
        if threshold is None or threshold < 0 or not self.question.text.strip():
            raise ValueError("A question and a finite non-negative minimum_effect are required")
        seeds = list(self.seeds)
        if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be distinct integers")
        if not self.factors or not self.conditions or "seed" in self.baseline:
            raise ValueError("Specify factors and conditions; seed is reserved for pairing")

        # Study settings and prediction targets must survive a JSON round trip unambiguously.
        def encoded(v: Any) -> str:
            return json.dumps(v, sort_keys=True, allow_nan=False)

        for key, values in self.factors.items():
            if key not in self.baseline or not isinstance(values, list) or not values:
                raise ValueError(f"Factor {key!r} needs a baseline and a list of alternatives")
            levels = [encoded(v) for v in [self.baseline[key], *values]]
            if len(levels) != len(set(levels)):
                raise ValueError(f"Repeated baseline or alternative for {key!r}")
        count = len(seeds) * len(self.conditions) * (1 + sum(map(len, self.factors.values())))
        if self.max_runs is not None and (type(self.max_runs) is not int or count > self.max_runs):
            raise ValueError(f"The complete paired design needs {count} runs (budget {self.max_runs})")

        runs: dict[str, dict[str, Any]] = {}
        contrasts: list[dict[str, Any]] = []
        seen = set()
        for i, (condition, settings) in enumerate(self.conditions.items()):
            if not condition.strip() or settings.keys() & (self.baseline.keys() | {"seed"}):
                raise ValueError(f"Invalid condition or overlapping control keys in {condition!r}")
            signature = encoded(settings)
            if signature in seen:
                raise ValueError("Two conditions specify the same settings")
            seen.add(signature)
            base = {**self.baseline, **settings}

            def arm(prefix: str, settings: dict[str, Any]) -> list[str]:
                ids = []
                for seed in seeds:
                    rid = f"{prefix}/seed-{seed}"
                    runs[rid] = dict(settings, seed=seed)
                    ids.append(rid)
                return ids

            control = arm(f"c{i}/control", base)
            for factor, alternatives in self.factors.items():
                for value in alternatives:
                    cid = f"contrast-{len(contrasts)}"
                    treatment = arm(cid, {**base, factor: value})
                    contrasts.append(
                        dict(
                            id=cid,
                            condition=condition,
                            factor=factor,
                            value=value,
                            control=control,
                            treatment=treatment,
                        )
                    )
        implications = []
        for name, rule in self.predictions.items():
            if not name.strip() or not rule.premise.strip() or rule.expect not in {"benefit", "harm", "negligible"}:
                raise ValueError(f"Invalid prediction {name!r}")
            matched = [
                c["id"]
                for c in contrasts
                if c["factor"] == rule.factor
                and encoded(c["value"]) == encoded(rule.value)
                and all(
                    k in self.conditions[c["condition"]] and encoded(self.conditions[c["condition"]][k]) == encoded(v)
                    for k, v in rule.when.items()
                )
            ]
            if not matched:
                raise ValueError(f"Prediction {name!r} has no matching planned comparison")
            implications.append(dict(id=name, **asdict(rule), comparisons=matched))
        plan = dict(
            question=self.question.to_dict(),
            minimum_effect=threshold,
            seeds=seeds,
            baseline=self.baseline,
            conditions=self.conditions,
            runs=runs,
            comparisons=contrasts,
            predictions=implications,
        )
        encoded(plan)
        return deepcopy(plan)

    def run(self, runner: ResearchRunner) -> dict[str, Any]:
        """Run the planned variants through the existing research runner protocol."""
        plan = self.plan()
        proposals = [
            ResearchProposal.from_variant(proposal_id=k, variant=deepcopy(v), hypothesis=self.question.text)
            for k, v in plan["runs"].items()
        ]
        trials = AutoResearchLoop(question=self.question, runner=runner, initial_proposals=proposals).run().runs
        return _analyze(plan, trials)

    def analyze(self, runs: Sequence[ResearchRunResult]) -> dict[str, Any]:
        """Analyze already collected runs against exactly the same planned variants."""
        return _analyze(self.plan(), runs)


def _analyze(plan: dict[str, Any], runs: Sequence[ResearchRunResult]) -> dict[str, Any]:
    observed = {}
    metric = plan["question"]["selection_metric"]
    sign = 1 if plan["question"]["direction"] == "max" else -1
    threshold = plan["minimum_effect"]
    for r in runs:
        if r.proposal_id in observed or r.proposal_id not in plan["runs"]:
            raise ValueError(f"Duplicate or unplanned result {r.proposal_id!r}")
        if variant_key(r.variant) != variant_key(plan["runs"][r.proposal_id]):
            raise ValueError(f"Returned configuration differs from the plan for {r.proposal_id!r}")
        observed[r.proposal_id] = r

    findings = {}
    summary: dict[str, list[str]] = {k: [] for k in ("benefit", "harm", "negligible", "uncertain", "incomplete")}
    for c in plan["comparisons"]:
        pairs, gains, missing = [], [], []
        for seed, a, b in zip(plan["seeds"], c["control"], c["treatment"], strict=True):
            scores = []
            for rid in (a, b):
                trial = observed.get(rid)
                reason = "missing run" if trial is None else selection_rejection(trial, metric)
                if reason is not None:
                    missing.append(dict(seed=seed, run=rid, reason=reason))
                elif trial is not None:
                    score = selection_value(trial, metric)
                    assert score is not None
                    scores.append(score)
            if len(scores) == 2:
                gain = sign * (scores[1] - scores[0])
                if not isfinite(gain):
                    raise ValueError(f"Non-finite paired effect for {a}, {b}")
                pairs.append(dict(seed=seed, control=scores[0], treatment=scores[1], gain=gain))
                gains.append(gain)
        status = "incomplete" if missing else "uncertain"
        interval = None
        if not missing and len(gains) >= 2:
            rng = random.Random(9001)
            draws = [mean(rng.choices(gains, k=len(gains))) for _ in range(2000)]
            cuts = quantiles(draws, n=1000, method="inclusive")
            lo, hi = cuts[24], cuts[974]
            interval = [lo, hi]
            if lo > threshold:
                status = "benefit"
            elif hi < -threshold:
                status = "harm"
            elif lo >= -threshold and hi <= threshold:
                status = "negligible"
        cid = c["id"]
        findings[cid] = dict(
            condition=c["condition"],
            factor=c["factor"],
            value=c["value"],
            pairs=pairs,
            exclusions=missing,
            mean_gain=mean(gains) if gains else None,
            interval=interval,
            wins=sum(g > 0 for g in gains),
            losses=sum(g < 0 for g in gains),
            ties=sum(g == 0 for g in gains),
            outcome=status,
        )
        summary[status].append(cid)

    deductions = {}
    for rule in plan["predictions"]:
        verdicts = {}
        for cid in rule["comparisons"]:
            evidence = findings[cid]
            expected = rule["expect"]
            interval = evidence["interval"]
            verdict = "unresolved"
            if evidence["outcome"] == expected:
                verdict = "consistent"
            elif interval is not None:
                lo, hi = interval
                if (
                    (expected == "benefit" and hi <= threshold)
                    or (expected == "harm" and lo >= -threshold)
                    or (expected == "negligible" and (lo > threshold or hi < -threshold))
                ):
                    verdict = "counterexample"
            verdicts[cid] = verdict
        overall = (
            "counterexample"
            if "counterexample" in verdicts.values()
            else "consistent"
            if set(verdicts.values()) == {"consistent"}
            else "unresolved"
        )
        deductions[rule["id"]] = dict(outcome=overall, evidence=verdicts)
    return dict(
        plan=plan, runs=[r.to_dict() for r in runs], findings=findings, induction=summary, deductions=deductions
    )
