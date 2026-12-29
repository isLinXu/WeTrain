"""Action registry — replaces hard-coded agent coordination with configurable actions.

Provides:
- ActionSpec: describes a single action (name, handler, parameters, validators).
- ActionRegistry: central registry for named actions with validation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActionSpec:
    """Describes a single action with optional validators."""

    name: str
    handler: Callable[..., Any]
    parameters: dict[str, Any] = field(default_factory=dict)
    validators: list[Callable[..., bool]] = field(default_factory=list)
    description: str = ""

    def validate(self, *args: Any, **kwargs: Any) -> bool:
        """Run all validators against the given arguments."""
        return all(v(*args, **kwargs) for v in self.validators)


class ActionRegistry:
    """Central registry for named actions with validation.

    Replaces hard-coded agent coordination with a configurable, extensible
    approach. Actions can be registered, validated, and invoked by name.

    Usage::

        registry = ActionRegistry()
        registry.register("freeze_layers", freeze_handler, {"module_names": []})
        registry.register("switch_optimizer", switch_handler, {"optimizer_name": "adam"})

        # List available actions
        registry.list_actions()  # ["freeze_layers", "switch_optimizer"]

        # Invoke an action
        spec = registry.get("freeze_layers")
        result = spec.handler(**spec.parameters)
    """

    def __init__(self) -> None:
        self._actions: dict[str, ActionSpec] = {}

    def register(
        self,
        name: str,
        handler: Callable[..., Any],
        parameters: dict[str, Any] | None = None,
        validators: list[Callable[..., bool]] | None = None,
        description: str = "",
    ) -> ActionSpec:
        """Register a named action with optional validators."""
        spec = ActionSpec(
            name=name,
            handler=handler,
            parameters=parameters or {},
            validators=validators or [],
            description=description,
        )
        self._actions[name] = spec
        return spec

    def get(self, name: str) -> ActionSpec | None:
        """Get an action spec by name, or None if not found."""
        return self._actions.get(name)

    def invoke(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Invoke a registered action by name with validation."""
        spec = self._actions.get(name)
        if spec is None:
            raise KeyError(f"Action '{name}' is not registered.")
        if not spec.validate(*args, **kwargs):
            raise ValueError(f"Action '{name}' failed validation.")
        return spec.handler(*args, **kwargs)

    def list_actions(self) -> list[str]:
        """Return sorted list of registered action names."""
        return sorted(self._actions.keys())

    def unregister(self, name: str) -> None:
        """Remove a registered action."""
        self._actions.pop(name, None)

    def describe(self, name: str) -> str:
        """Return the description of a registered action."""
        spec = self._actions.get(name)
        if spec is None:
            return ""
        return spec.description
