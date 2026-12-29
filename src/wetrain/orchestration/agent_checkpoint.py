"""Explicit, JSON-native checkpoint support for agent-owned decision state."""

from __future__ import annotations

import math
from collections.abc import Iterable
from copy import deepcopy
from typing import Any


def _agent_tree(agents: Iterable[Any]) -> list[tuple[tuple[int, ...], Any]]:
    result: list[tuple[tuple[int, ...], Any]] = []
    ancestors: set[int] = set()

    def visit(path: tuple[int, ...], agent: Any) -> None:
        identity = id(agent)
        if identity in ancestors:
            raise ValueError("Agent tree contains a cycle")
        ancestors.add(identity)
        try:
            result.append((path, agent))
            children = getattr(agent, "children", ())
            if isinstance(children, (list, tuple)):
                for index, child in enumerate(children):
                    visit((*path, index), child)
        finally:
            ancestors.remove(identity)

    for index, agent in enumerate(agents):
        visit((index,), agent)
    return result


def _class_name(agent: Any) -> str:
    cls = agent.__class__
    return f"{cls.__module__}.{cls.__qualname__}"


def _agent_name(agent: Any) -> str:
    return str(getattr(agent, "name", agent.__class__.__name__))


def _validate_json_value(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Agent checkpoint value contains a non-finite number at {path}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for key, item in value.items():
            _validate_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"Agent checkpoint values must be JSON-native at {path}")


def _config_for(agent: Any, path: tuple[int, ...]) -> dict[str, Any] | None:
    getter = getattr(agent, "checkpoint_config", None)
    if not callable(getter):
        return None
    config = getter()
    if config is None:
        return None
    if not isinstance(config, dict):
        raise TypeError(f"Agent {_agent_name(agent)} checkpoint_config must return a dictionary or None")
    _validate_json_value(config, f"agent_config[{list(path)}]")
    return deepcopy(config)


def _state_for(agent: Any) -> dict[str, Any] | None:
    getter = getattr(agent, "checkpoint_state", None)
    if not callable(getter):
        return None
    state = getter()
    if state is None:
        return None
    validate = getattr(agent, "validate_checkpoint_state", None)
    load = getattr(agent, "load_checkpoint_state", None)
    if not callable(validate) or not callable(load):
        raise TypeError(
            f"Checkpointable agent {_agent_name(agent)} must implement validate_checkpoint_state and "
            "load_checkpoint_state"
        )
    validate(state)
    if not isinstance(state, dict):
        raise ValueError(f"Agent {_agent_name(agent)} checkpoint state must be a dictionary")
    _validate_json_value(state, f"agent_state[{_agent_name(agent)}]")
    return deepcopy(state)


def collect_agent_checkpoint_state(agents: Iterable[Any]) -> dict[str, Any] | None:
    """Capture the agent tree, declared configuration, and resumable state.

    When any agent declares state or configuration, schema v3 records the full
    attached tree, including stateless nodes, so resume can detect topology
    changes. A tree containing only undeclared stateless agents keeps the legacy
    no-agent-state behavior. Custom agents bind static options with
    ``checkpoint_config`` and resumable state with the state hooks.
    """
    nodes: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    seen_stateful_objects: set[int] = set()
    tree = _agent_tree(agents)
    for path, agent in tree:
        config = _config_for(agent, path)
        nodes.append({
            "path": list(path),
            "name": _agent_name(agent),
            "class": _class_name(agent),
            "config": config,
        })
        state = _state_for(agent)
        if state is None:
            continue
        identity = id(agent)
        if identity in seen_stateful_objects:
            raise ValueError("A checkpointable agent cannot appear multiple times in the agent tree")
        seen_stateful_objects.add(identity)
        entries.append({
            "path": list(path),
            "name": _agent_name(agent),
            "class": _class_name(agent),
            "state": state,
        })
    if not nodes or (not entries and not any(node["config"] is not None for node in nodes)):
        return None
    return {"schema_version": 3, "topology": nodes, "entries": entries}


def _parse_path(path_value: Any, *, field: str) -> tuple[int, ...]:
    if (
        not isinstance(path_value, list)
        or not path_value
        or any(type(index) is not int or index < 0 for index in path_value)
    ):
        raise ValueError(f"Resume failed: {field} path is invalid")
    return tuple(path_value)


def _parse_entries(entries: Any) -> dict[tuple[int, ...], dict[str, Any]]:
    if not isinstance(entries, list):
        raise ValueError("Resume failed: agent_state entries must be a list")
    recorded: dict[tuple[int, ...], dict[str, Any]] = {}
    expected_keys = {"path", "name", "class", "state"}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != expected_keys:
            raise ValueError("Resume failed: agent_state entry has an invalid shape")
        path_value = entry["path"]
        path = _parse_path(path_value, field="agent_state")
        if path in recorded:
            raise ValueError("Resume failed: agent_state contains duplicate paths")
        if not isinstance(entry["name"], str) or not isinstance(entry["class"], str):
            raise ValueError("Resume failed: agent_state identity must be strings")
        if not isinstance(entry["state"], dict):
            raise ValueError("Resume failed: agent checkpoint state must be a dictionary")
        _validate_json_value(entry["state"], f"agent_state[{path_value}]")
        recorded[path] = entry
    return recorded


def _prepare_entries(
    recorded: dict[tuple[int, ...], dict[str, Any]],
    current: dict[tuple[int, ...], tuple[Any, str, str, dict[str, Any] | None, dict[str, Any] | None]],
) -> list[tuple[Any, dict[str, Any]]]:
    current_stateful = {path for path, node in current.items() if node[4] is not None}
    if set(recorded) != current_stateful:
        raise ValueError("Resume failed: checkpointable agent topology does not match the checkpoint")

    prepared: list[tuple[Any, dict[str, Any]]] = []
    for path in sorted(current_stateful):
        agent, name, class_name, _config, _current_state = current[path]
        entry = recorded[path]
        if entry["name"] != name or entry["class"] != class_name:
            raise ValueError(f"Resume failed: agent identity does not match at path {list(path)}")
        state = deepcopy(entry["state"])
        try:
            agent.validate_checkpoint_state(state)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Resume failed: agent state is invalid for {name}: {exc}") from exc
        prepared.append((agent, state))
    return prepared


def _adapter_state(state: Any) -> dict[str, Any] | None:
    adapter_keys = {"schema_version", "configuration", "outcomes", "updates", "agent_knobs"}
    if isinstance(state, dict):
        if set(state) == adapter_keys:
            return state
        for key in ("base_state", "stateful"):
            nested = state.get(key)
            found = _adapter_state(nested)
            if found is not None:
                return found
    return None


def _agent_state_configuration(state: Any) -> dict[str, Any] | None:
    if not isinstance(state, dict):
        return None
    configuration = state.get("configuration")
    result = dict(configuration) if isinstance(configuration, dict) else None
    lifecycle = state.get("lifecycle")
    if not isinstance(lifecycle, dict) and isinstance(state.get("stateful"), dict):
        lifecycle = state["stateful"].get("lifecycle")
    if isinstance(lifecycle, dict) and "cooldown_steps" in lifecycle:
        if result is None:
            result = {}
        result["cooldown_steps"] = lifecycle["cooldown_steps"]
    if result is not None:
        return result
    for key in ("base_state", "stateful"):
        nested = _agent_state_configuration(state.get(key))
        if nested is not None:
            return nested
    return None


def _legacy_state_matches_config(state: Any, config: dict[str, Any] | None) -> bool:
    """Recover a pre-v3 fingerprint from state fields when the old schema had none."""
    if config is None:
        return True
    agent_config = config.get("agent")
    adapter_config = config.get("policy_adapter")
    if agent_config is None and adapter_config is None:
        # Custom checkpoint_config overrides are opaque; exact identity is the
        # only compatible representation available in a legacy entry.
        return False

    adapter = _adapter_state(state)
    if adapter_config is not None:
        if adapter is None or adapter.get("configuration") != adapter_config:
            return False

    if agent_config is not None:
        saved_config = _agent_state_configuration(state)
        if saved_config is None:
            return False
        expected = {key: value for key, value in agent_config.items() if key != "client"}
        if adapter is not None:
            knobs = adapter.get("agent_knobs", {})
            if isinstance(knobs, dict):
                for key in ("patience", "plateau_patience", "reduce_factor", "aggressive_factor", "cooldown_steps"):
                    if key in expected and key in knobs:
                        expected[key] = knobs[key]
        if saved_config != expected:
            return False
    return True


def _legacy_v2_config_matches(
    saved_config: Any,
    current_config: dict[str, Any] | None,
    entry: dict[str, Any] | None,
) -> bool:
    if saved_config == current_config:
        return True
    if current_config is None:
        return False
    if isinstance(saved_config, dict) and set(current_config) == {"agent"}:
        return bool(saved_config == current_config["agent"])
    if isinstance(saved_config, dict) and set(current_config) == {"policy_adapter"}:
        return bool(saved_config == current_config["policy_adapter"])
    if entry is None:
        return False
    state = entry.get("state")
    if not _legacy_state_matches_config(state, current_config):
        return False
    if saved_config is None:
        return True
    agent_config = current_config.get("agent")
    adapter_config = current_config.get("policy_adapter")
    if adapter_config is not None and saved_config == adapter_config:
        return True
    if agent_config is not None:
        comparable_agent = {key: value for key, value in agent_config.items() if key != "client"}
        if saved_config == comparable_agent:
            return True
    return False


def prepare_agent_checkpoint_restore(
    payload: dict[str, Any], agents: Iterable[Any]
) -> list[tuple[Any, dict[str, Any]]]:
    """Validate topology, static configuration, and all state without mutation."""
    saved = payload.get("agent_state")
    current: dict[
        tuple[int, ...], tuple[Any, str, str, dict[str, Any] | None, dict[str, Any] | None]
    ] = {}
    seen_stateful_objects: set[int] = set()
    for path, agent in _agent_tree(agents):
        config = _config_for(agent, path)
        state = _state_for(agent)
        if state is not None:
            if id(agent) in seen_stateful_objects:
                raise ValueError("Resume failed: a checkpointable agent appears multiple times in the agent tree")
            seen_stateful_objects.add(id(agent))
        current[path] = (agent, _agent_name(agent), _class_name(agent), config, state)

    if saved is None:
        if any(node[4] is not None for node in current.values()):
            raise ValueError("Resume failed: checkpoint is missing state for configured checkpointable agents")
        if any(node[3] is not None for node in current.values()):
            raise ValueError("Resume failed: checkpoint is missing the configured Agent topology and fingerprint")
        return []
    if not isinstance(saved, dict) or type(saved.get("schema_version")) is not int:
        raise ValueError("Resume failed: unsupported agent_state schema")

    version = saved["schema_version"]
    if version not in {1, 2, 3}:
        raise ValueError("Resume failed: unsupported agent_state schema")
    recorded = _parse_entries(saved.get("entries"))
    if version == 1:
        # Schema v1 omitted topology fingerprints. Reconstruct a fingerprint
        # only when the saved state itself carries enough configuration data.
        for path, (_agent, _name, _saved_class, config, _state) in current.items():
            if config is None:
                continue
            entry = recorded.get(path)
            if entry is None or not _legacy_state_matches_config(entry["state"], config):
                raise ValueError("Resume failed: legacy agent checkpoint has no matching configuration fingerprint")
        return _prepare_entries(recorded, current)
    topology = saved.get("topology")
    if not isinstance(topology, list):
        raise ValueError("Resume failed: agent_state topology must be a list")
    saved_nodes: dict[tuple[int, ...], dict[str, Any]] = {}
    expected_node_keys = {"path", "name", "class", "config"}
    for node in topology:
        if not isinstance(node, dict) or set(node) != expected_node_keys:
            raise ValueError("Resume failed: agent_state topology node has an invalid shape")
        path_value = node["path"]
        path = _parse_path(path_value, field="agent_state topology")
        if path in saved_nodes:
            raise ValueError("Resume failed: agent_state topology contains duplicate paths")
        if not isinstance(node["name"], str) or not isinstance(node["class"], str):
            raise ValueError("Resume failed: agent_state topology identity must be strings")
        config = node["config"]
        if config is not None and not isinstance(config, dict):
            raise ValueError("Resume failed: agent_state topology config must be an object or null")
        if config is not None:
            _validate_json_value(config, f"agent_state.topology[{path_value}].config")
        saved_nodes[path] = node

    if set(saved_nodes) != set(current):
        raise ValueError("Resume failed: Agent topology does not match the checkpoint")
    for path, (_agent, name, class_name, config, _state) in current.items():
        node = saved_nodes[path]
        if node["name"] != name or node["class"] != class_name:
            raise ValueError(f"Resume failed: agent identity does not match at path {list(path)}")
        compatible = (
            node["config"] == config
            if version == 3
            else _legacy_v2_config_matches(node["config"], config, recorded.get(path))
        )
        if not compatible:
            raise ValueError(f"Resume failed: agent configuration does not match at path {list(path)} ({name})")

    return _prepare_entries(recorded, current)


def restore_agent_checkpoint_state(prepared: list[tuple[Any, dict[str, Any]]]) -> None:
    """Apply preflighted agent state; failures are handled by Runtime's recovery gate."""
    for agent, state in prepared:
        agent.load_checkpoint_state(deepcopy(state))
