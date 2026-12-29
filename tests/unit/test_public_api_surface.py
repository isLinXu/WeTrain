"""Machine checks for the public API and flat-module shim convergence policy."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import ModuleType

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROOT = PROJECT_ROOT / "src" / "wetrain"
SPECIAL_ROOT_MODULES = {"__init__.py", "__main__.py", "architecture_resolver.py"}
SHADOWED_PACKAGE_MODULES = {"cli", "dashboard", "stability"}
FIRST_PARTY_SCAN_ROOTS = ("src", "tests", "examples", "scripts")

# A small number of tests intentionally exercise the frozen compatibility
# surface. Everything else in first-party code must import canonical modules.
FLAT_IMPORT_ALLOWLIST = {
    Path("tests/unit/test_backends_modules.py"): {"torch_backend"},
    Path("tests/unit/test_data_state_checkpoint.py"): {"torch_backend"},
    Path("tests/unit/test_supervisor.py"): {"supervisor"},
}

BACKENDS_IMPLEMENTATION_SHIM_TARGETS = {
    "tracking": "wetrain.ops.tracking",
    "multi_objective": "wetrain.ops.multi_objective",
    "action_registry": "wetrain.orchestration.action_registry",
    "rl_loop": "wetrain.orchestration.rl_loop",
    "memory_compression": "wetrain.memory.compression",
    "multi_gpu": "wetrain.torch.multi_gpu",
}

BACKENDS_LIGHTWEIGHT_CANONICAL_TARGETS = sorted(
    set(BACKENDS_IMPLEMENTATION_SHIM_TARGETS.values()) - {"wetrain.torch.multi_gpu"}
)

BACKENDS_IMPORT_ALLOWLIST = {
    Path("tests/unit/test_backends_modules.py"),
    Path("tests/unit/test_data_state_checkpoint.py"),
}

TORCH_DEPENDENT_FLAT_MODULES = {
    "auxiliary_losses",
    "deepspeed_backend",
    "loss_strategy",
    "spec_runner",
    "torch_adapter",
    "torch_backend",
    "torch_checkpoint",
    "torch_components",
    "torch_dataset_codec",
    "torch_distributed",
    "torch_loss",
    "torch_loss_codec",
    "torch_model_codec",
    "torch_mutations",
    "torch_optimizer_codec",
    "torch_scheduler_codec",
    "torch_step",
    "torch_utils",
}

TORCH_DEPENDENT_TOP_LEVEL_EXPORTS = {
    "CallableLossStrategy",
    "DefaultLossStrategy",
    "LossStrategy",
    "ReducingLossStrategy",
    "SampleWeightFn",
    "TorchComponents",
    "TorchDatasetCodecRegistry",
    "TorchExperiment",
    "TorchLossCodecRegistry",
    "TorchModelCodecRegistry",
    "TorchOptimizerCodecRegistry",
    "TorchSchedulerCodecRegistry",
    "build_components_from_spec",
    "build_dataloader_from_spec",
    "build_loss_from_spec",
    "build_model_from_spec",
    "build_optimizer_from_spec",
    "build_scheduler_from_spec",
    "experiment_from_spec",
    "register_module_builder",
    "resolve_torch_device",
    "run_spec",
    "run_torch_autotrain",
}

# Existing underscore-prefixed re-exports are compatibility accidents. They are
# frozen for v0.6.x, but must not expand. New code must use canonical public
# symbols instead of these private implementation helpers.
FROZEN_PRIVATE_EXPORTS = {
    "_sandbox_clone.py": {"_RECORDS", "_atomic", "_attributes", "_mutable_ids"},
    "agent_checkpoint.py": {"_agent_tree"},
    "agent_shared.py": {"_ReadOnlySharedView"},
    "async_agent.py": {"_clone_graph"},
    "composite.py": {"_expand_agent_decision"},
    "distributed.py": {"_aggregate_metrics", "_compute_histograms", "_detect_divergences"},
    "distributed_mutation.py": {"_fnv1a_hash", "_hash_dict", "_hash_sequence"},
    "goal.py": {"_finite_metric_value"},
    "llm.py": {"_is_reasoning_model", "_resolve_max_tokens"},
    "runtime_core.py": {"_RuntimeCore"},
    "specs.py": {"_validate_json_value"},
    "torch_backend.py": {
        "_activation_mean",
        "_batch_size",
        "_detect_device_from_model",
        "_export_optimizer_kwargs",
        "_gradient_norm",
        "_move_batch_to_device",
        "_parameter_norm",
        "_serialize_torch_value",
    },
    "torch_distributed.py": {"_default_loopback_interface"},
    "torch_utils.py": {
        "_activation_mean",
        "_batch_size",
        "_clip_gradient_norm",
        "_coerce_loss_strategy",
        "_export_optimizer_kwargs",
        "_gradient_norm",
        "_move_batch_to_device",
        "_parameter_norm",
        "_serialize_torch_value",
        "_tensor_l2_norm",
    },
}


def _root_module_files() -> list[Path]:
    return sorted(ROOT.glob("*.py"))


def _compatibility_module_files() -> list[Path]:
    return [path for path in _root_module_files() if path.name not in SPECIAL_ROOT_MODULES]


def _literal_all(tree: ast.Module) -> list[str]:
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            return []
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return value
    return []


def _top_level_shim_warning_calls(tree: ast.Module) -> list[ast.Call]:
    return [
        node.value
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_warn_flat_shim_import"
    ]


def _torch_available() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except ModuleNotFoundError:
        return False


def _canonical_warning_targets(*, include_torch_dependent: bool = True) -> set[str]:
    targets: set[str] = set()
    for path in _compatibility_module_files():
        if path.stem in SHADOWED_PACKAGE_MODULES:
            continue
        if not include_torch_dependent and path.stem in TORCH_DEPENDENT_FLAT_MODULES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for call in _top_level_shim_warning_calls(tree):
            if len(call.args) != 2:
                continue
            canonical_arg = call.args[1]
            if isinstance(canonical_arg, ast.Constant) and isinstance(canonical_arg.value, str):
                targets.add(canonical_arg.value)
    return targets


def test_flat_module_inventory_is_frozen() -> None:
    root_modules = {path.name for path in _root_module_files()}
    compatibility_modules = root_modules - SPECIAL_ROOT_MODULES

    assert SPECIAL_ROOT_MODULES <= root_modules
    assert len(root_modules) == 97
    assert len(compatibility_modules) == 94


def test_reachable_shims_warn_with_correct_replacement_targets() -> None:
    flat_modules = {item.stem for item in _compatibility_module_files()} - SHADOWED_PACKAGE_MODULES
    offenders: dict[str, list[str]] = {}

    for path in _compatibility_module_files():
        if path.stem in SHADOWED_PACKAGE_MODULES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = _top_level_shim_warning_calls(tree)
        problems = []
        for node in calls:
            if len(node.args) != 2 or node.keywords:
                problems.append("warning call must pass exactly two positional arguments")
                continue
            shim_arg, canonical_arg = node.args
            if not isinstance(shim_arg, ast.Constant) or not isinstance(shim_arg.value, str):
                problems.append("shim module argument is not a string literal")
                continue
            if not isinstance(canonical_arg, ast.Constant) or not isinstance(canonical_arg.value, str):
                problems.append("canonical module argument is not a string literal")
                continue
            expected_shim = f"wetrain.{path.stem}"
            if shim_arg.value != expected_shim:
                problems.append(f"warning names {shim_arg.value}, expected {expected_shim}")
            canonical_parts = canonical_arg.value.split(".")
            if len(canonical_parts) < 2 or canonical_parts[0] != "wetrain":
                problems.append(f"canonical target is not a wetrain module: {canonical_arg.value}")
            elif canonical_parts[1] in flat_modules:
                problems.append(f"canonical target still points at a flat shim: {canonical_arg.value}")
            elif importlib.util.find_spec(canonical_arg.value) is None:
                problems.append(f"canonical target does not exist: {canonical_arg.value}")

        if len(calls) != 1:
            problems.append(f"expected exactly one warning call, found {len(calls)}")
        if problems:
            offenders[path.name] = problems

    assert offenders == {}


def test_canonical_warning_targets_preserve_shim_exports() -> None:
    offenders: dict[str, list[str]] = {}
    missing_sentinel = object()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for path in _compatibility_module_files():
            if path.stem in SHADOWED_PACKAGE_MODULES:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            calls = _top_level_shim_warning_calls(tree)
            if len(calls) != 1 or len(calls[0].args) != 2:
                continue
            canonical_arg = calls[0].args[1]
            if not isinstance(canonical_arg, ast.Constant) or not isinstance(canonical_arg.value, str):
                continue

            if not _torch_available() and path.stem in TORCH_DEPENDENT_FLAT_MODULES:
                continue
            shim = importlib.import_module(f"wetrain.{path.stem}")
            canonical = importlib.import_module(canonical_arg.value)
            problems = []
            for name in getattr(shim, "__all__", []):
                shim_value = getattr(shim, name, missing_sentinel)
                if shim_value is missing_sentinel:
                    problems.append(f"shim export missing at runtime: {name}")
                    continue
                if isinstance(shim_value, ModuleType):
                    continue
                canonical_value = getattr(canonical, name, missing_sentinel)
                if canonical_value is missing_sentinel:
                    problems.append(f"canonical target missing export: {name}")
                elif canonical_value is not shim_value:
                    problems.append(f"canonical target exports a different object: {name}")
            if problems:
                offenders[path.name] = problems

    assert offenders == {}


def test_flat_compatibility_modules_are_pure_reexport_shims() -> None:
    offenders: dict[str, list[str]] = {}
    for path in _compatibility_module_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstring = ast.get_docstring(tree) or ""
        definitions = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        problems = []
        if "shim" not in docstring.lower():
            problems.append("missing shim docstring")
        if definitions:
            problems.extend(f"defines {name}" for name in definitions)
        if problems:
            offenders[path.name] = problems

    assert offenders == {}


def test_private_reexports_do_not_expand() -> None:
    actual: dict[str, set[str]] = {}
    for path in _compatibility_module_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        private = {name for name in _literal_all(tree) if name.startswith("_")}
        if private:
            actual[path.name] = private

    for module, names in actual.items():
        assert module in FROZEN_PRIVATE_EXPORTS, f"new private re-export module: {module}"
        assert names <= FROZEN_PRIVATE_EXPORTS[module], (
            f"{module} added private compatibility exports: {sorted(names - FROZEN_PRIVATE_EXPORTS[module])}"
        )


def _resolve_relative_import(path: Path, node: ast.ImportFrom) -> str:
    try:
        relative = path.relative_to(PROJECT_ROOT / "src")
    except ValueError:
        return ""

    package_parts = list(relative.parent.parts)
    if node.level > 1:
        trim = node.level - 1
        if trim > len(package_parts):
            return ""
        package_parts = package_parts[:-trim]
    if node.module:
        package_parts.extend(node.module.split("."))
    return ".".join(package_parts)


def _flat_imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    flat_modules = {item.stem for item in _compatibility_module_files()} - SHADOWED_PACKAGE_MODULES
    imported: set[str] = set()

    def add_if_flat(module: str) -> None:
        parts = module.split(".")
        if len(parts) == 2 and parts[0] == "wetrain" and parts[1] in flat_modules:
            imported.add(parts[1])

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative_import(path, node)
                if node.module:
                    add_if_flat(base)
                elif base == "wetrain":
                    imported.update(alias.name for alias in node.names if alias.name in flat_modules)
            elif node.module == "wetrain":
                imported.update(alias.name for alias in node.names if alias.name in flat_modules)
            elif node.module:
                add_if_flat(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                add_if_flat(alias.name)
    return imported


def _flat_patch_target_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    flat_modules = {item.stem for item in _compatibility_module_files()} - SHADOWED_PACKAGE_MODULES
    imported: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        is_patch_target = (
            isinstance(func, ast.Name)
            and func.id == "patch"
            or isinstance(func, ast.Attribute)
            and func.attr in {"patch", "setattr"}
        )
        if not is_patch_target:
            continue
        target = node.args[0]
        if not isinstance(target, ast.Constant) or not isinstance(target.value, str):
            continue
        for module in flat_modules:
            prefix = f"wetrain.{module}"
            if target.value == prefix or target.value.startswith(f"{prefix}."):
                imported.add(module)
    return imported


def test_first_party_code_does_not_import_flat_compatibility_modules() -> None:
    offenders: dict[str, list[str]] = {}
    for root_name in FIRST_PARTY_SCAN_ROOTS:
        for path in sorted((PROJECT_ROOT / root_name).rglob("*.py")):
            relative = path.relative_to(PROJECT_ROOT)
            allowed = FLAT_IMPORT_ALLOWLIST.get(relative, set())
            used = _flat_imported_modules(path) | _flat_patch_target_modules(path)
            disallowed = sorted(used - allowed)
            if disallowed:
                offenders[str(relative)] = disallowed

    assert offenders == {}


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_direct_flat_shim_import_emits_future_warning() -> None:
    result = _run_python(
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import wetrain.runtime\n"
        "print(len(caught), [item.category.__name__ for item in caught], "
        "[item.filename for item in caught], [str(item.message) for item in caught])"
    )

    assert result.returncode == 0, result.stderr
    assert "1 ['FutureWarning'] ['<string>']" in result.stdout
    assert "wetrain.runtime is a deprecated compatibility shim" in result.stdout
    assert "use wetrain.core.runtime instead" in result.stdout


def test_package_and_canonical_imports_do_not_emit_shim_warnings() -> None:
    canonical_targets = sorted(
        _canonical_warning_targets(include_torch_dependent=_torch_available())
        | (set(BACKENDS_LIGHTWEIGHT_CANONICAL_TARGETS) if not _torch_available() else set(BACKENDS_IMPLEMENTATION_SHIM_TARGETS.values()))
    )
    result = _run_python(
        "import importlib\n"
        "import warnings\n"
        f"targets = {canonical_targets!r}\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import wetrain\n"
        "    for target in targets:\n"
        "        importlib.import_module(target)\n"
        "print([str(item.message) for item in caught])"
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_shadowed_flat_modules_are_not_normal_import_targets() -> None:
    for name in sorted(SHADOWED_PACKAGE_MODULES):
        module = importlib.import_module(f"wetrain.{name}")
        assert hasattr(module, "__path__"), f"wetrain.{name} unexpectedly resolved to the flat shim"


def test_torch_free_import_surface_remains_lightweight() -> None:
    flat_modules = {item.stem for item in _compatibility_module_files()} - SHADOWED_PACKAGE_MODULES
    lightweight_shims = sorted(flat_modules - TORCH_DEPENDENT_FLAT_MODULES)
    torch_shims = sorted(TORCH_DEPENDENT_FLAT_MODULES)
    torch_exports = sorted(TORCH_DEPENDENT_TOP_LEVEL_EXPORTS)
    result = _run_python(
        "import importlib\n"
        "import json\n"
        "import sys\n"
        "import warnings\n"
        "from importlib.abc import MetaPathFinder\n"
        "class BlockTorchImports(MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('PyTorch intentionally blocked', name='torch')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockTorchImports())\n"
        "warnings.simplefilter('ignore', FutureWarning)\n"
        f"lightweight_shims = {lightweight_shims!r}\n"
        f"torch_shims = {torch_shims!r}\n"
        f"torch_exports = set({torch_exports!r})\n"
        "lightweight_failures = []\n"
        "torch_shim_unexpected = []\n"
        "for stem in lightweight_shims:\n"
        "    try:\n"
        "        importlib.import_module('wetrain.' + stem)\n"
        "    except Exception as exc:\n"
        "        lightweight_failures.append((stem, type(exc).__name__, str(exc)))\n"
        f"for target in {BACKENDS_LIGHTWEIGHT_CANONICAL_TARGETS!r}:\n"
        "    try:\n"
        "        importlib.import_module(target)\n"
        "    except Exception as exc:\n"
        "        lightweight_failures.append((target, type(exc).__name__, str(exc)))\n"
        "for stem in torch_shims:\n"
        "    try:\n"
        "        importlib.import_module('wetrain.' + stem)\n"
        "    except ModuleNotFoundError as exc:\n"
        "        missing = exc.name or ''\n"
        "        if missing != 'torch' and not missing.startswith('torch.'):\n"
        "            torch_shim_unexpected.append((stem, 'wrong-missing-module', missing))\n"
        "    except Exception as exc:\n"
        "        torch_shim_unexpected.append((stem, type(exc).__name__, str(exc)))\n"
        "    else:\n"
        "        torch_shim_unexpected.append((stem, 'imported-without-torch', ''))\n"
        "import wetrain\n"
        "top_level_unexpected = []\n"
        "for name in dict.fromkeys(wetrain.__all__):\n"
        "    try:\n"
        "        getattr(wetrain, name)\n"
        "    except ModuleNotFoundError as exc:\n"
        "        missing = exc.name or ''\n"
        "        torch_missing = missing == 'torch' or missing.startswith('torch.')\n"
        "        if not torch_missing or name not in torch_exports:\n"
        "            top_level_unexpected.append((name, 'unexpected-missing-module', missing))\n"
        "    except Exception as exc:\n"
        "        top_level_unexpected.append((name, type(exc).__name__, str(exc)))\n"
        "    else:\n"
        "        if name in torch_exports:\n"
        "            top_level_unexpected.append((name, 'resolved-without-torch', ''))\n"
        "print(json.dumps({\n"
        "    'lightweight_failures': lightweight_failures,\n"
        "    'torch_shim_unexpected': torch_shim_unexpected,\n"
        "    'top_level_unexpected': top_level_unexpected,\n"
        "}))"
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "lightweight_failures": [],
        "torch_shim_unexpected": [],
        "top_level_unexpected": [],
    }


def test_top_level_lazy_exports_do_not_use_flat_shims() -> None:
    import wetrain

    flat_modules = {item.stem for item in _compatibility_module_files()} - SHADOWED_PACKAGE_MODULES
    offenders = {}
    for name, (module_path, _attr) in wetrain._lazy_attr_map.items():
        first_component = module_path.lstrip(".").split(".", 1)[0]
        if first_component in flat_modules:
            offenders[name] = module_path

    assert offenders == {}


def test_top_level_public_exports_resolve() -> None:
    import wetrain

    torch_available = _torch_available()
    missing = []
    import_failures = {}
    for name in dict.fromkeys(wetrain.__all__):
        try:
            getattr(wetrain, name)
        except AttributeError:
            missing.append(name)
        except ModuleNotFoundError as exc:
            missing_module = exc.name or ""
            torch_missing = missing_module == "torch" or missing_module.startswith("torch.")
            if not torch_available and torch_missing and name in TORCH_DEPENDENT_TOP_LEVEL_EXPORTS:
                continue
            import_failures[name] = f"{missing_module}: {exc}"

    assert missing == []
    assert import_failures == {}


def _backends_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = _resolve_relative_import(path, node) if node.level else (node.module or "")
            if module == "wetrain.backends" or module.startswith("wetrain.backends."):
                imported.add(module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "wetrain.backends" or alias.name.startswith("wetrain.backends."):
                    imported.add(alias.name)
    return imported


def test_first_party_code_does_not_import_deprecated_backends_package() -> None:
    offenders: dict[str, list[str]] = {}
    for root_name in FIRST_PARTY_SCAN_ROOTS:
        for path in sorted((PROJECT_ROOT / root_name).rglob("*.py")):
            relative = path.relative_to(PROJECT_ROOT)
            if relative in BACKENDS_IMPORT_ALLOWLIST:
                continue
            used = sorted(_backends_imports(path))
            if used:
                offenders[str(relative)] = used

    assert offenders == {}


def test_backends_implementation_modules_are_pure_canonical_reexports() -> None:
    offenders: dict[str, list[str]] = {}
    for stem, canonical_name in BACKENDS_IMPLEMENTATION_SHIM_TARGETS.items():
        path = ROOT / "backends" / f"{stem}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstring = ast.get_docstring(tree) or ""
        definitions = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        problems = []
        if canonical_name not in docstring:
            problems.append(f"docstring does not name canonical target {canonical_name}")
        if definitions:
            problems.extend(f"defines {name}" for name in definitions)
        if problems:
            offenders[path.name] = problems

    assert offenders == {}


def test_backends_package_exports_preserve_canonical_object_identity() -> None:
    torch_available = _torch_available()
    missing_or_different: dict[str, str] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        backends = importlib.import_module("wetrain.backends")
        for name in backends.__all__:
            module_name = backends._LAZY_EXPORTS[name]
            if not torch_available and module_name.startswith("wetrain.torch"):
                continue
            try:
                canonical = importlib.import_module(module_name)
                legacy_value = getattr(backends, name)
                canonical_value = getattr(canonical, name)
            except Exception as exc:  # noqa: BLE001 - report all export failures as one table
                missing_or_different[name] = f"{type(exc).__name__}: {exc}"
                continue
            if legacy_value is not canonical_value:
                missing_or_different[name] = f"{module_name} exports a different object"

    assert missing_or_different == {}


def test_backends_implementation_shims_preserve_canonical_object_identity() -> None:
    torch_available = _torch_available()
    missing_or_different: dict[str, list[str]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for stem, canonical_name in BACKENDS_IMPLEMENTATION_SHIM_TARGETS.items():
            if not torch_available and canonical_name.startswith("wetrain.torch"):
                continue
            shim = importlib.import_module(f"wetrain.backends.{stem}")
            canonical = importlib.import_module(canonical_name)
            problems = []
            for name in shim.__all__:
                if getattr(shim, name) is not getattr(canonical, name):
                    problems.append(name)
            if problems:
                missing_or_different[stem] = problems

    assert missing_or_different == {}


def test_backends_package_import_emits_future_warning() -> None:
    result = _run_python(
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import wetrain.backends\n"
        "print(len(caught), [item.category.__name__ for item in caught], "
        "[item.filename for item in caught], [str(item.message) for item in caught])"
    )

    assert result.returncode == 0, result.stderr
    assert "1 ['FutureWarning'] ['<string>']" in result.stdout
    assert "wetrain.backends is a deprecated compatibility package" in result.stdout
    assert "wetrain.ops" in result.stdout
    assert "wetrain.orchestration" in result.stdout
    assert "wetrain.memory" in result.stdout
    assert "wetrain.torch" in result.stdout


def test_backends_submodule_import_emits_package_future_warning() -> None:
    result = _run_python(
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import wetrain.backends.tracking\n"
        "print(len(caught), [item.category.__name__ for item in caught], "
        "[item.filename for item in caught], [str(item.message) for item in caught])"
    )

    assert result.returncode == 0, result.stderr
    assert "1 ['FutureWarning'] ['<string>']" in result.stdout
    assert "wetrain.backends is a deprecated compatibility package" in result.stdout


def test_backends_package_remains_lightweight_without_torch() -> None:
    result = _run_python(
        "import json\n"
        "import sys\n"
        "import warnings\n"
        "from importlib.abc import MetaPathFinder\n"
        "class BlockTorchImports(MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('PyTorch intentionally blocked', name='torch')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockTorchImports())\n"
        "warnings.simplefilter('ignore', FutureWarning)\n"
        "import wetrain.backends as backends\n"
        "problems = []\n"
        "for name in ['TrackerHub', 'ActionRegistry', 'MemoryCompressor', 'MultiObjectiveOptimizer']:\n"
        "    try:\n"
        "        getattr(backends, name)\n"
        "    except Exception as exc:\n"
        "        problems.append((name, type(exc).__name__, str(exc)))\n"
        "for name in ['TorchRuntimeAdapter', 'MultiGPUConfig', 'setup_ddp']:\n"
        "    try:\n"
        "        getattr(backends, name)\n"
        "    except ModuleNotFoundError as exc:\n"
        "        missing = exc.name or ''\n"
        "        if missing != 'torch' and not missing.startswith('torch.'):\n"
        "            problems.append((name, 'wrong-missing-module', missing))\n"
        "    except Exception as exc:\n"
        "        problems.append((name, type(exc).__name__, str(exc)))\n"
        "    else:\n"
        "        problems.append((name, 'resolved-without-torch', ''))\n"
        "print(json.dumps(problems))"
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []
