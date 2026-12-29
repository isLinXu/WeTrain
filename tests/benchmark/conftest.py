"""Provide a no-op ``benchmark`` fixture when pytest-benchmark is not installed.

This allows ``pytest tests/`` to collect and run benchmark tests as regular
tests (calling the function once) without requiring the ``pytest-benchmark``
plugin. When the plugin *is* installed, this fixture must NOT be defined,
because conftest fixtures override plugin fixtures and the plugin then
crashes with an INTERNALERROR on unexpected funcarg types.
"""

from __future__ import annotations

import pytest

try:  # conditionally yield to the real plugin fixture
    import pytest_benchmark  # noqa: F401

    _HAS_PYTEST_BENCHMARK = True
except ImportError:
    _HAS_PYTEST_BENCHMARK = False


def _noop_benchmark(func, *args, **kwargs):
    """Call the function once and return its result."""
    return func(*args, **kwargs)


if not _HAS_PYTEST_BENCHMARK:

    @pytest.fixture
    def benchmark():
        """Fallback benchmark fixture when pytest-benchmark is absent."""
        return _noop_benchmark
