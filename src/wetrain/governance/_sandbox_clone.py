"""Checked state copying for trusted in-process policy previews.

No pickle/deepcopy hooks or constructors are invoked by the default copier.
Opaque resources require caller factories; this is not a Python security sandbox.
"""
from __future__ import annotations

from collections import ChainMap, OrderedDict, defaultdict, deque
from collections.abc import Callable, Mapping
from enum import Enum
from types import MappingProxyType, MethodType
from typing import Any

from ..agents.base import AgentDecision, BaseAgent
from ..agents.policy import AgentPolicyAdapter
from ..core.goal import Goal
from ..core.graph import Graph, GraphEdge, GraphNode
from ..core.state import StateHistoryConfig, TrainingState
from ..core.state_layers import TypedLayer
from ..memory.outcome import MutationOutcome
from ..orchestration.agent_shared import AgentSnapshot, SharedAgentBus, SharedPublishRejection, _ReadOnlySharedView
from .policy import InterventionPolicy, InterventionRule, InterventionTracker, NumericLimit
from .supervisor import HumanSupervisor, ReviewRequest

CloneFactories = Mapping[type, Callable[[Any], Any]]
_RECORDS = {
    Graph, GraphNode, GraphEdge, Goal, TrainingState, StateHistoryConfig, TypedLayer,
    InterventionRule, InterventionTracker, NumericLimit, ReviewRequest, AgentDecision,
    AgentPolicyAdapter, MutationOutcome, AgentSnapshot, SharedAgentBus,
    SharedPublishRejection, _ReadOnlySharedView, ChainMap,
}


class SandboxCloneError(ValueError):
    """Preview inputs cannot be isolated using the declared clone contract."""


def _atomic(value: Any) -> bool:
    return (type(value) in (type(None), bool, int, float, complex, str, bytes)
            or isinstance(value, type)
            or isinstance(value, Enum) and type(value.value) in (str, int, float, bool, type(None)))


def _attributes(value: Any) -> dict[str, Any]:
    try:
        attributes = dict(object.__getattribute__(value, '__dict__'))
    except AttributeError:
        attributes = {}
    for cls in type(value).__mro__:
        slots = vars(cls).get('__slots__', ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name in ('__dict__', '__weakref__'):
                continue
            if name.startswith('__') and not name.endswith('__'):
                name = f'_{cls.__name__.lstrip("_")}{name}'
            try:
                attributes[name] = object.__getattribute__(value, name)
            except AttributeError:
                continue
    return attributes


def _mutable_ids(value: Any, seen: set[int] | None = None) -> set[int]:
    """Inspect instance fields/containers, never globals, closures or class state."""
    seen = set() if seen is None else seen
    if _atomic(value) or id(value) in seen:
        return set()
    seen.add(id(value))
    kind = type(value)
    result = set() if kind in (tuple, frozenset, MethodType) else {id(value)}
    if kind in (dict, OrderedDict, defaultdict, MappingProxyType):
        children = [item for pair in value.items() for item in pair]
        if kind is defaultdict:
            children.append(value.default_factory)
    elif kind in (list, tuple, set, frozenset, deque):
        children = list(value)
    elif kind is MethodType:
        children = [value.__self__]
    else:
        children = list(_attributes(value).values())
    for child in children:
        result.update(_mutable_ids(child, seen))
    return result


class StateCloner:
    def __init__(self, factories: CloneFactories | None = None) -> None:
        self.factories = factories or {}
        self.memo: dict[int, Any] = {}

    def isolated(self, value: Any) -> Any:
        result = self.clone(value)
        if _mutable_ids(value) & _mutable_ids(result):
            raise SandboxCloneError('Sandbox clone shares mutable state with live inputs; provide independent factories')
        return result

    def clone(self, value: Any, path: str = 'inputs') -> Any:
        result: Any
        if _atomic(value):
            return value
        key, kind = id(value), type(value)
        if key in self.memo:
            return self.memo[key]
        factory = self.factories.get(kind)
        if factory is not None:
            try:
                result = factory(value)
            except Exception as exc:
                raise SandboxCloneError(f'Sandbox clone factory failed at {path} ({kind.__name__})') from exc
            if result is value:
                raise SandboxCloneError(f'Sandbox clone factory returned its live input at {path}')
            if isinstance(value, BaseAgent) and not isinstance(result, BaseAgent):
                raise SandboxCloneError(f'Agent clone factory must return a BaseAgent at {path}')
            self.memo[key] = result
            return result
        if kind in (dict, OrderedDict, defaultdict):
            result = kind() if kind is not defaultdict else defaultdict(self.clone(value.default_factory, path))
            self.memo[key] = result
            for name, item in value.items():
                result[self.clone(name, path)] = self.clone(item, f'{path}[{name!s}]')
            return result
        if kind is MappingProxyType:
            backing: dict[Any, Any] = {}
            result = MappingProxyType(backing)
            self.memo[key] = result
            for name, item in value.items():
                backing[self.clone(name, path)] = self.clone(item, f'{path}[{name!s}]')
            return result
        if kind in (list, set, deque):
            result = deque(maxlen=value.maxlen) if kind is deque else kind()
            self.memo[key] = result
            for index, item in enumerate(value):
                copied = self.clone(item, f'{path}[{index}]')
                result.add(copied) if kind is set else result.append(copied)
            return result
        if kind in (tuple, frozenset):
            items = [self.clone(item, f'{path}[{index}]') for index, item in enumerate(value)]
            # A tuple may participate in a cycle through a list/object.
            if key not in self.memo:
                self.memo[key] = kind(items)
            return self.memo[key]
        if kind is MethodType:
            result = MethodType(value.__func__, self.clone(value.__self__, path))
            self.memo[key] = result
            return result
        if kind in _RECORDS or isinstance(value, (BaseAgent, HumanSupervisor, InterventionPolicy)):
            if isinstance(value, (BaseAgent, HumanSupervisor, InterventionPolicy)):
                for cls in kind.__mro__:
                    for name, item in vars(cls).items():
                        if not name.startswith('__') and type(item) in (dict, list, set, deque, defaultdict, OrderedDict):
                            raise SandboxCloneError(
                                f'Mutable class state at {path}.{name}; provide an independent clone factory'
                            )
            result = object.__new__(kind)
            self.memo[key] = result
            for name, item in _attributes(value).items():
                object.__setattr__(result, name, self.clone(item, f'{path}.{name}'))
            return result
        raise SandboxCloneError(
            f'Unsupported sandbox state at {path}: {kind.__module__}.{kind.__qualname__}; '
            'provide clone_factories for an independent preview resource'
        )
