"""Causal ExperimentMemory prior extraction & shadow-branch generation.

Turns historical ``ExperimentMemory`` records (from ``ShadowForkOrchestrator``,
``AutoTrain``, or governed runs) into actionable causal priors:

1. Infers a **safe LR ceiling** from historical constraint-violating / rejected
   trials (e.g., KL-explosion branches) so subsequent runs do not waste compute
   re-testing known failure regimes.
2. Identifies the highest-performing feasible LR under the target objective.
3. Synthesizes a focused set of ``ShadowBranchSpec`` candidates bounded strictly
   below the causal ceiling for the next lookahead fork.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal

from wetrain.memory.core import ExperimentMemory
from wetrain.orchestration.shadow_fork import ShadowBranchSpec

ObjectiveMode = Literal["maximize", "minimize"]


@dataclass(slots=True)
class CausalPriorRecommendation:
    """Actionable prior synthesized from historical ExperimentMemory records."""

    recommended_lr: float | None
    safe_lr_ceiling: float | None
    best_historical_metric: float | None
    feasible_count: int
    rejected_count: int
    shadow_candidates: list[ShadowBranchSpec] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_lr": self.recommended_lr,
            "safe_lr_ceiling": self.safe_lr_ceiling,
            "best_historical_metric": self.best_historical_metric,
            "feasible_count": self.feasible_count,
            "rejected_count": self.rejected_count,
            "shadow_candidates": [
                {"name": b.name, "config": dict(b.config), "tags": list(b.tags)}
                for b in self.shadow_candidates
            ],
            "rationale": list(self.rationale),
        }


def _extract_lr(record: Mapping[str, Any]) -> float | None:
    diagnostics = record.get("diagnostics")
    if isinstance(diagnostics, Mapping):
        cfg = diagnostics.get("config")
        if isinstance(cfg, Mapping):
            for key in ("lr", "learning_rate"):
                raw = cfg.get(key)
                if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                    val = float(raw)
                    if isfinite(val) and val > 0.0:
                        return val
    opt = record.get("optimization")
    if isinstance(opt, Mapping):
        raw = opt.get("learning_rate")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = float(raw)
            if isfinite(val) and val > 0.0:
                return val
    return None


def _is_rejected(record: Mapping[str, Any], *, max_kl: float | None, kl_metric: str) -> bool:
    tags = record.get("tags")
    if isinstance(tags, Mapping) and tags.get("feasible") is False:
        return True
    diagnostics = record.get("diagnostics")
    if isinstance(diagnostics, Mapping):
        if diagnostics.get("feasible") is False:
            return True
        violations = diagnostics.get("violation_reasons")
        if isinstance(violations, list) and len(violations) > 0:
            return True
    if max_kl is not None:
        metrics = record.get("metrics")
        if isinstance(metrics, Mapping) and kl_metric in metrics:
            raw_kl = metrics[kl_metric]
            if isinstance(raw_kl, (int, float)) and not isinstance(raw_kl, bool):
                if float(raw_kl) > max_kl:
                    return True
    return False


class CausalPriorAdvisor:
    """Extracts causal LR ceilings and shadow-fork priors from ``ExperimentMemory``."""

    def __init__(
        self,
        *,
        objective_metric: str = "margin",
        objective_mode: ObjectiveMode = "maximize",
        kl_metric: str = "kl_penalty",
        max_kl: float | None = 0.15,
        ceiling_safety_factor: float = 0.6,
        min_lr: float = 1e-6,
        max_lr: float = 1e-3,
    ) -> None:
        if not (0.0 < ceiling_safety_factor < 1.0):
            raise ValueError("ceiling_safety_factor must be in (0, 1)")
        self.objective_metric = objective_metric
        self.objective_mode: ObjectiveMode = objective_mode
        self.kl_metric = kl_metric
        self.max_kl = max_kl
        self.ceiling_safety_factor = ceiling_safety_factor
        self.min_lr = min_lr
        self.max_lr = max_lr

    def recommend(
        self,
        memory: ExperimentMemory,
        *,
        fallback_lr: float = 5e-5,
        tag_filter: Mapping[str, Any] | None = None,
    ) -> CausalPriorRecommendation:
        """Analyze historical memory records and synthesize safe LR + shadow candidates."""
        records = memory.records()
        rationale: list[str] = []
        feasible_points: list[tuple[float, float]] = []
        rejected_lrs: list[float] = []

        for rec in records:
            if tag_filter:
                tags = rec.get("tags")
                if not isinstance(tags, Mapping):
                    continue
                if any(tags.get(k) != v for k, v in tag_filter.items()):
                    continue

            lr = _extract_lr(rec)
            if lr is None:
                continue

            if _is_rejected(rec, max_kl=self.max_kl, kl_metric=self.kl_metric):
                rejected_lrs.append(lr)
                continue

            metrics = rec.get("metrics")
            if not isinstance(metrics, Mapping):
                continue
            raw_obj = metrics.get(self.objective_metric)
            if isinstance(raw_obj, (int, float)) and not isinstance(raw_obj, bool):
                obj = float(raw_obj)
                if isfinite(obj):
                    feasible_points.append((lr, obj))

        safe_ceiling: float | None = None
        if rejected_lrs:
            min_failed_lr = min(rejected_lrs)
            safe_ceiling = max(self.min_lr, min(self.max_lr, min_failed_lr * self.ceiling_safety_factor))
            rationale.append(
                f"Detected {len(rejected_lrs)} rejected trial(s) with min failed lr={min_failed_lr:.2e}; "
                f"set causal safe_lr_ceiling={safe_ceiling:.2e} (factor={self.ceiling_safety_factor})."
            )

        best_lr: float | None = None
        best_metric: float | None = None
        if feasible_points:
            if self.objective_mode == "maximize":
                best_lr, best_metric = max(feasible_points, key=lambda pair: pair[1])
            else:
                best_lr, best_metric = min(feasible_points, key=lambda pair: pair[1])
            rationale.append(
                f"Best feasible historical trial among {len(feasible_points)} records: "
                f"lr={best_lr:.2e} ({self.objective_metric}={best_metric:.4f})."
            )
        else:
            rationale.append(
                f"No feasible historical records matched; using fallback_lr={fallback_lr:.2e}."
            )

        anchor_lr = best_lr if best_lr is not None else fallback_lr
        upper_bound = safe_ceiling if safe_ceiling is not None else self.max_lr
        recommended_lr = max(self.min_lr, min(upper_bound, anchor_lr))

        # Synthesize distinct focused shadow branches strictly within [min_lr, upper_bound].
        raw_specs = [
            ("conservative", max(self.min_lr, recommended_lr * 0.5)),
            ("recommended", recommended_lr),
            ("exploratory", min(upper_bound, recommended_lr * 1.5)),
        ]
        if abs(raw_specs[2][1] - raw_specs[1][1]) < 1e-12:
            raw_specs[2] = ("exploratory", max(self.min_lr, recommended_lr * 0.75))

        candidates: list[ShadowBranchSpec] = []
        seen_lrs: list[float] = []
        for label, cand_lr in raw_specs:
            if any(abs(cand_lr - existing) < 1e-12 for existing in seen_lrs):
                continue
            seen_lrs.append(cand_lr)
            candidates.append(
                ShadowBranchSpec(
                    name=f"causal_{label}_{cand_lr:.1e}",
                    config={"lr": cand_lr},
                    tags=["causal_prior", label],
                )
            )

        return CausalPriorRecommendation(
            recommended_lr=recommended_lr,
            safe_lr_ceiling=safe_ceiling,
            best_historical_metric=best_metric,
            feasible_count=len(feasible_points),
            rejected_count=len(rejected_lrs),
            shadow_candidates=candidates,
            rationale=rationale,
        )
