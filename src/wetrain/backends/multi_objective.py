"""Deprecated compatibility re-export shim; use ``wetrain.ops.multi_objective`` instead."""

from ..ops.multi_objective import MultiObjectiveOptimizer, MultiObjectiveResult, ObjectiveSpec, ScalarizationStrategy

__all__ = [
    'ObjectiveSpec',
    'ScalarizationStrategy',
    'MultiObjectiveResult',
    'MultiObjectiveOptimizer',
]
