"""The two complete Python examples on the landing page are executable contracts."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def snippets() -> list[str]:
    def extract(name: str) -> list[str]:
        return re.findall(r"```python\n(.*?)\n```", (ROOT / name).read_text(encoding="utf-8"), re.S)

    blocks = extract("README.md")
    assert blocks == extract("README.zh-CN.md")
    return blocks


def test_readme_kl_replay(capsys):
    exec(snippets()[1], {})
    assert capsys.readouterr().out.splitlines() == ["1.0 [5]", "0.1 [3, 4, 5]"]


def test_readme_adamw(capsys):
    pytest.importorskip("torch")
    source = snippets()[0]
    exec(source, {})
    skip, result = capsys.readouterr().out.splitlines()
    assert skip.startswith("Skipped 8 ") and "grad_norm_exceeded" in skip
    assert float(result) == pytest.approx(1.933, abs=1e-4)
    exec(source.replace("max_grad_norm=6.0", "max_grad_norm=200.0"), {})
    assert float(capsys.readouterr().out.strip()) == pytest.approx(0.4618, abs=1e-4)
