"""Catch stale terminal recordings without requiring an encoder in CI."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.record_demo_gifs import NAMES

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", NAMES)
def test_demo_recording(name: str, tmp_path: Path) -> None:
    relative = f"docs/assets/terminal/{name}"
    cast = (ROOT / (relative + ".cast")).read_bytes()
    header, *events = [json.loads(line) for line in cast.splitlines()]
    assert header["version"] == 2
    assert all(event[1] == "o" for event in events)
    assert [event[0] for event in events] == sorted(event[0] for event in events)
    terminal = "".join(event[2] for event in events).replace("\r\n", "\n")
    actual = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "wetrain", "demo", name],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert terminal == f"$ python -m wetrain demo {name}\n{actual.stdout}$ "
    gif = (ROOT / (relative + ".gif")).read_bytes()
    assert gif.startswith(b"GIF89a") and gif.endswith(b";")
    assert b"NETSCAPE2.0" in gif
    assert hashlib.sha256(cast).hexdigest().encode("ascii") in gif
    for file in ["README.md", "README.zh-CN.md"]:
        section = (ROOT / file).read_text(encoding="utf-8").split(f"### {name}\n")[1].split("\n##")[0]
        assert f'src="{relative}.gif"' in section
        assert f"]({relative}.cast)" in section
        assert "prefers-reduced-motion: reduce" in section
