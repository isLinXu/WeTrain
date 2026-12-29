"""Shared work-unit extraction contract for foreign framework callbacks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class ForeignStepContext:
    """One native training observation offered to an optional data extractor.

    ``native_event`` contains the framework callback objects for this boundary.
    Its shape is integration-specific; the remaining fields are framework-neutral.
    """

    framework: str
    phase: str
    step: int
    epoch: int | None
    metrics: Mapping[str, float]
    native_event: Mapping[str, Any]


@dataclass(frozen=True)
class WorkUnit:
    """Work represented by one event.

    ``global`` counts are already complete and must agree across ranks;
    ``rank_local`` counts are summed by the foreign adapter. An omitted scope is
    accepted for single-process runs, but distributed runs must declare one.
    """

    count: float
    name: str
    scope: str | None = None


StepDataExtractor = Callable[[ForeignStepContext], WorkUnit | None]


def extract_work_unit_data(
    extractor: StepDataExtractor | None,
    *,
    framework: str,
    step: int,
    epoch: int | None,
    metrics: Mapping[str, float],
    native_event: Mapping[str, Any],
) -> dict[str, Any]:
    """Run and validate an opt-in work-unit extractor for a training event."""
    if extractor is None:
        return {}
    context = ForeignStepContext(
        framework=framework,
        phase="training",
        step=step,
        epoch=epoch,
        metrics=MappingProxyType(dict(metrics)),
        native_event=MappingProxyType(dict(native_event)),
    )
    work = extractor(context)
    if work is None:
        return {}
    if not isinstance(work, WorkUnit):
        raise TypeError("work_unit_extractor must return WorkUnit or None")
    if work.scope is not None and (
        not isinstance(work.scope, str) or work.scope not in {"global", "rank_local"}
    ):
        raise ValueError("work-unit scope must be 'global' or 'rank_local'")
    if isinstance(work.count, bool) or not isinstance(work.count, Real):
        raise ValueError("work-unit count must be positive globally or non-negative per rank")
    try:
        count = float(work.count)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("work-unit count must be positive globally or non-negative per rank") from exc
    if not isfinite(count) or count < 0 or (work.scope != "rank_local" and count == 0):
        raise ValueError("work-unit count must be positive globally or non-negative per rank")
    if not isinstance(work.name, str) or not work.name.strip():
        raise ValueError("work-unit name must be a non-empty string")
    data = {
        "work_units": count,
        "work_unit_name": work.name.strip(),
    }
    if work.scope is not None:
        data["work_unit_scope"] = work.scope
    return data


def normalize_work_unit_declaration(data: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate one rank's optional work declaration before a collective merge."""
    has_count = "work_units" in data
    has_name = "work_unit_name" in data
    has_scope = "work_unit_scope" in data
    if has_count != has_name:
        raise ValueError("work_units and work_unit_name must be supplied together")
    if not has_count:
        if has_scope:
            raise ValueError("work_unit_scope requires work_units and work_unit_name")
        return None

    scope = data.get("work_unit_scope")
    if scope is not None and (not isinstance(scope, str) or scope not in {"global", "rank_local"}):
        raise ValueError("work-unit scope must be 'global' or 'rank_local'")
    raw_count = data["work_units"]
    if isinstance(raw_count, bool) or not isinstance(raw_count, Real):
        raise ValueError("work-unit count must be positive globally or non-negative per rank")
    try:
        count = float(raw_count)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("work-unit count must be positive globally or non-negative per rank") from exc
    if not isfinite(count) or count < 0 or (scope != "rank_local" and count == 0):
        raise ValueError("work-unit count must be positive globally or non-negative per rank")

    raw_name = data["work_unit_name"]
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("work-unit name must be a non-empty string")
    return {"count": count, "name": raw_name.strip(), "scope": scope}


def aggregate_work_unit_declarations(
    declarations: Sequence[Mapping[str, Any] | None],
) -> dict[str, Any]:
    """Normalize rank-local declarations to one global count, failing closed."""
    if not declarations:
        raise ValueError("at least one work-unit declaration is required")
    present = [declaration for declaration in declarations if declaration is not None]
    if not present:
        return {}
    if len(present) != len(declarations):
        raise ValueError("all distributed ranks must provide the same work-unit declaration")

    names = {declaration["name"] for declaration in present}
    scopes = {declaration["scope"] for declaration in present}
    if len(names) != 1:
        raise ValueError("work-unit names must match across distributed ranks")
    if len(scopes) != 1:
        raise ValueError("work-unit scopes must match across distributed ranks")

    scope = present[0]["scope"]
    if scope is None:
        if len(present) > 1:
            raise ValueError("distributed work-unit scope must be explicit: 'global' or 'rank_local'")
        scope = "global"
    counts = [float(declaration["count"]) for declaration in present]
    if scope == "global":
        if any(count != counts[0] for count in counts[1:]):
            raise ValueError("global work-unit counts must match across distributed ranks")
        total = counts[0]
    else:
        try:
            total = fsum(counts)
        except OverflowError as exc:
            raise ValueError("aggregated work-unit count must be finite") from exc
        if not isfinite(total) or total <= 0:
            raise ValueError("aggregated work-unit count must be finite and positive")

    return {
        "work_units": total,
        "work_unit_name": present[0]["name"],
        "work_unit_scope": "global",
    }


def try_extract_work_unit_data(
    extractor: StepDataExtractor | None,
    **context: Any,
) -> tuple[dict[str, Any], str | None]:
    """Capture extractor failures so the adapter can fail all distributed ranks together."""
    try:
        return extract_work_unit_data(extractor, **context), None
    except Exception as exc:  # noqa: BLE001
        return {}, f"{type(exc).__name__}: {exc}"


__all__ = ["ForeignStepContext", "StepDataExtractor", "WorkUnit"]
