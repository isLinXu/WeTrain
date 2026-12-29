"""Lightweight dashboard file server with auto-refresh for WeTrain artifacts.

Uses only the Python standard library — no FastAPI / Flask / Tornado required.
"""

from __future__ import annotations

import http.server
import io
import os
import socket
import threading
import webbrowser
from collections.abc import Mapping
from pathlib import Path
from time import sleep
from typing import Any
from urllib.parse import urlsplit

# Inject a tiny auto-refresh script into any HTML page served.
_REFRESH_SNIPPET = b"""
<script>
(function(){
  const ws = new WebSocket('ws://' + location.host + '/__live');
  ws.onmessage = function(e){
    if (e.data === 'reload') location.reload();
  };
  ws.onclose = function(){
    setTimeout(function(){ location.reload(); }, 2000);
  };
})();
</script>
"""

# Fallback when WebSocket is unavailable — long-poll via a hidden iframe.
_LONG_POLL_SNIPPET = b"""
<script>
(function(){
  var last = __WETRAIN_REVISION__;
  function poll(){
    fetch('/__poll?t=' + Date.now(), {cache: 'no-store'}).then(function(r){
      if (!r.ok) throw new Error('poll failed: ' + r.status);
      return r.text();
    }).then(function(t){
      var ts = parseInt(t, 10);
      if (!Number.isFinite(ts)) throw new Error('invalid poll version');
      if (ts !== last) { location.reload(); return; }
      else { setTimeout(poll, 2000); }
    }).catch(function(){ setTimeout(poll, 5000); });
  }
  poll();
})();
</script>
"""


class _DashboardHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP request handler that injects live-reload into HTML pages."""

    index_pages = ("index.html", "index.htm")
    html_extensions = (".html", ".htm")
    live_clients: list[Any] = []
    _mtime_cache: dict[str, int] = {}
    _change_id = 0

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/__poll":
            self._send_poll()
            return
        if path == "/__live":
            self._send_live_upgrade()
            return
        super().do_GET()

    def send_head(self) -> Any:
        """Inject reload code before sending headers so Content-Length is exact."""
        path = self.translate_path(self.path)
        html_path = path
        if os.path.isdir(html_path):
            for index in self.index_pages:
                candidate = os.path.join(html_path, index)
                if os.path.isfile(candidate):
                    html_path = candidate
                    break
            else:
                return super().send_head()

        if not html_path.lower().endswith(self.html_extensions):
            return super().send_head()

        try:
            with open(html_path, "rb") as source:
                modified = os.fstat(source.fileno()).st_mtime
                data = self._inject_refresh(source.read(), html_path)
        except OSError:
            self.send_error(404, "File not found")
            return None

        self.send_response(200)
        self.send_header("Content-type", self.guess_type(html_path))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Last-Modified", self.date_time_string(modified))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        return io.BytesIO(data)

    def _send_poll(self) -> None:
        body = str(self._change_id).encode("ascii")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_live_upgrade(self) -> None:
        # Attempt WebSocket upgrade (not implemented in stdlib, so this path
        # is just a placeholder — clients will fall back to long-poll).
        self.send_response(426)  # Upgrade Required
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(b"use /__poll")))
        self.end_headers()
        self.wfile.write(b"use /__poll")

    def end_headers(self) -> None:
        # Inject CORS so a future JS dashboard can fetch from another origin.
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def _inject_refresh(self, data: bytes, path: str) -> bytes:
        if not path.lower().endswith(self.html_extensions):
            return data
        # Append the long-poll snippet right before </body> if present,
        # otherwise at the end.
        idx = data.rfind(b"</body>")
        snippet = _LONG_POLL_SNIPPET.replace(
            b"__WETRAIN_REVISION__", str(self._change_id).encode("ascii")
        )
        if idx >= 0:
            return data[:idx] + snippet + data[idx:]
        return data + snippet



def _scan_dashboard_files(root: Path) -> dict[str, int]:
    """Return a file snapshot used by the dashboard refresh watcher."""
    return {str(path): path.stat().st_mtime_ns for path in root.rglob("*") if path.is_file()}


def _update_dashboard_snapshot(snapshot: Mapping[str, int]) -> bool:
    """Publish additions, edits, and deletions as a monotonically increasing revision."""
    current = dict(snapshot)
    if current == _DashboardHandler._mtime_cache:
        return False
    _DashboardHandler._mtime_cache = current
    _DashboardHandler._change_id += 1
    return True


def _port_in_use(port: int, host: str = "") -> bool:
    """Return True if a TCP server cannot bind ``port`` on ``host``."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind((host, port))
        return False
    except OSError:
        return True
    finally:
        probe.close()


def _find_free_port(start: int, host: str = "", attempts: int = 20) -> int:
    """Return the first free port at or after ``start`` within ``attempts``."""
    for candidate in range(start, start + attempts):
        if not _port_in_use(candidate, host):
            return candidate
    raise OSError(
        f"No free port found in range {start}-{start + attempts - 1}. "
        "Is a FastAPI server ([server] extra) already running?"
    )


def resolve_port(port: int, *, auto_port: bool = False, host: str = "") -> int:
    """Resolve the port to bind, detecting conflicts.

    Raises ``OSError`` with an actionable message when ``port`` is taken and
    ``auto_port`` is False; otherwise falls back to the next free port. This
    guards against the silent collision between ``dashboard serve`` (default
    8080) and an already-running FastAPI ``[server]`` process.
    """
    if not _port_in_use(port, host):
        return port
    if auto_port:
        return _find_free_port(port + 1, host)
    raise OSError(
        f"Port {port} is already in use (a FastAPI [server] process or another "
        f"dashboard may be bound to it). Choose a different --port or pass "
        f"auto_port=True to pick the next free port."
    )


def serve_dashboard(
    directory: str | Path,
    *,
    port: int = 8080,
    open_browser: bool = True,
    watch_interval: float = 2.0,
    auto_port: bool = False,
) -> None:
    """Start a lightweight file server for a dashboard directory.

    Automatically opens the browser and watches for file changes,
    triggering a page reload via a long-poll mechanism. If ``port`` is already
    bound, a clear error is raised unless ``auto_port`` is True, in which case
    the next free port is used.
    """
    root = Path(directory).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dashboard directory not found: {root}")

    port = resolve_port(port, auto_port=auto_port)

    # Pre-compute mtimes for all files so the poll endpoint can report
    # when anything has changed.
    _DashboardHandler._mtime_cache = _scan_dashboard_files(root)
    _DashboardHandler._change_id = 0

    def _watcher() -> None:
        """Background thread that periodically rescans mtimes."""
        while True:
            sleep(watch_interval)
            _update_dashboard_snapshot(_scan_dashboard_files(root))

    watcher = threading.Thread(target=_watcher, daemon=True)
    watcher.start()

    os.chdir(str(root))
    server = http.server.HTTPServer(("", port), _DashboardHandler)
    url = f"http://localhost:{port}"
    print(f"Serving WeTrain dashboard at {url}")
    print(f"  Root: {root}")
    print("  Press Ctrl+C to stop")

    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
        server.shutdown()
