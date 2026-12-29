"""Unit tests for the lightweight dashboard file server helpers."""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import HTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import urlopen

import pytest

from wetrain.dashboard.serve import (
    _DashboardHandler,
    _find_free_port,
    _port_in_use,
    _scan_dashboard_files,
    _update_dashboard_snapshot,
    resolve_port,
)


def _bind_free_port() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("", 0))
    sock.listen(1)
    return sock, sock.getsockname()[1]


@contextmanager
def _serve_directory(root: Path) -> Iterator[str]:
    previous_cache = _DashboardHandler._mtime_cache
    previous_change_id = _DashboardHandler._change_id
    _DashboardHandler._mtime_cache = _scan_dashboard_files(root)
    _DashboardHandler._change_id = 0
    server = HTTPServer(
        ("127.0.0.1", 0),
        partial(_DashboardHandler, directory=str(root)),
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        _DashboardHandler._mtime_cache = previous_cache
        _DashboardHandler._change_id = previous_change_id


class TestPortResolution:
    def test_free_port_returned_unchanged(self) -> None:
        sock, port = _bind_free_port()
        sock.close()
        assert resolve_port(port) == port

    def test_raises_on_conflict_without_auto_port(self) -> None:
        sock, port = _bind_free_port()
        try:
            assert _port_in_use(port) is True
            with pytest.raises(OSError, match="already in use"):
                resolve_port(port)
        finally:
            sock.close()

    def test_auto_port_falls_back_to_free_port(self) -> None:
        sock, port = _bind_free_port()
        try:
            resolved = resolve_port(port, auto_port=True)
            assert resolved != port
            assert _port_in_use(resolved) is False
        finally:
            sock.close()

    def test_find_free_port_skips_bound_port(self) -> None:
        sock, port = _bind_free_port()
        try:
            free = _find_free_port(port)
            assert free != port
            assert free > port
        finally:
            sock.close()


def test_html_injection_has_complete_body_and_correct_content_length(tmp_path: Path) -> None:
    original = b"<html><body><p>dashboard</p></body></html>"
    (tmp_path / "index.html").write_bytes(original)

    with _serve_directory(tmp_path) as base_url:
        with urlopen(base_url + "/") as response:
            body = response.read()
            declared_length = int(response.headers["Content-Length"])

    assert declared_length == len(body)
    assert body.startswith(original[: original.index(b"</body>")])
    assert body.count(b"fetch('/__poll?t=' + Date.now()") == 1
    assert b"var last = 0;" in body
    assert b"__WETRAIN_REVISION__" not in body
    assert body.index(b"fetch('/__poll") < body.index(b"</body>")
    assert body.endswith(b"</body></html>")


def test_htm_directory_index_also_receives_refresh_injection(tmp_path: Path) -> None:
    original = b"<html><body><p>legacy extension</p></body></html>"
    (tmp_path / "index.htm").write_bytes(original)

    with _serve_directory(tmp_path) as base_url:
        with urlopen(base_url + "/") as response:
            body = response.read()
            declared_length = int(response.headers["Content-Length"])

    assert declared_length == len(body)
    assert b"fetch('/__poll?t=' + Date.now()" in body
    assert body.endswith(b"</body></html>")


def test_poll_query_returns_revision_for_add_edit_and_delete(tmp_path: Path) -> None:
    index = tmp_path / "index.html"
    index.write_text("<html><body>v1</body></html>", encoding="utf-8")

    with _serve_directory(tmp_path) as base_url:
        assert _update_dashboard_snapshot(_scan_dashboard_files(tmp_path)) is False
        with urlopen(base_url + "/__poll?t=1234") as response:
            initial_revision = response.read()
            initial_length = int(response.headers["Content-Length"])
            assert response.status == 200
        assert initial_revision == b"0"
        assert initial_length == len(initial_revision)

        previous_mtime = index.stat().st_mtime_ns
        index.write_text("<html><body>v2</body></html>", encoding="utf-8")
        os.utime(index, ns=(previous_mtime + 1_000_000_000, previous_mtime + 1_000_000_000))
        assert _update_dashboard_snapshot(_scan_dashboard_files(tmp_path)) is True

        added = tmp_path / "new.html"
        added.write_text("<html><body>new</body></html>", encoding="utf-8")
        assert _update_dashboard_snapshot(_scan_dashboard_files(tmp_path)) is True

        with urlopen(base_url + "/__poll?t=5678") as response:
            added_revision = response.read()
        assert added_revision == b"2"
        with urlopen(base_url + "/index.html") as response:
            refreshed_page = response.read()
        assert b"var last = 2;" in refreshed_page

        added.unlink()
        assert _update_dashboard_snapshot(_scan_dashboard_files(tmp_path)) is True
        with urlopen(base_url + "/__poll?t=9012") as response:
            deleted_revision = response.read()
            declared_length = int(response.headers["Content-Length"])
        assert deleted_revision == b"3"
        assert declared_length == len(deleted_revision)
