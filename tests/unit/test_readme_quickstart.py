"""Keep the bilingual landing page snippets and framework entry points executable."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def snippet(marker: str) -> str:
    def extract(name: str) -> list[str]:
        return re.findall(r"```python\n(.*?)\n```", (ROOT / name).read_text(encoding="utf-8"), re.S)

    blocks = extract("README.md")
    assert blocks == extract("README.zh-CN.md")
    (match,) = [block for block in blocks if marker in block]
    return match


def test_readme_kl_replay(capsys):
    exec(snippet("trace = "), {})
    assert capsys.readouterr().out.splitlines() == ["1.0 [5]", "0.1 [3, 4, 5]"]


def test_readme_adamw(capsys):
    pytest.importorskip("torch")
    source = snippet("torch.optim.AdamW")
    exec(source, {})
    skip, result = capsys.readouterr().out.splitlines()
    assert skip.startswith("Skipped 8 ") and "grad_norm_exceeded" in skip
    assert float(result) == pytest.approx(1.933, abs=1e-4)
    exec(source.replace("max_grad_norm=6.0", "max_grad_norm=200.0"), {})
    assert float(capsys.readouterr().out.strip()) == pytest.approx(0.4618, abs=1e-4)


def test_attach_pytorch_snippet():
    torch = pytest.importorskip("torch")
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scope = {"optimizer": optimizer}
    exec(snippet("wetrain.attach(optimizer)"), scope)
    parameter.grad = torch.tensor([3.0, 4.0])
    optimizer.step()
    monitor = scope["monitor"]
    assert monitor.summary()["last_metrics"]["grad_norm"] == 5.0
    monitor.detach()


def test_readme_trainer_and_framework_commands():
    assert snippet("wetrain.attach(trainer)") == "import wetrain\nmonitor = wetrain.attach(trainer)"
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
    for name in ("README.md", "README.zh-CN.md"):
        readme = (ROOT / name).read_text(encoding="utf-8")
        assert f"git clone --depth 1 --branch v{version} https://github.com/isLinXu/WeTrain.git\ncd WeTrain" in readme
        for key in ("pytorch", "hf", "trl", "lightning"):
            extra = "huggingface" if key == "hf" else key
            script = f"examples/quickstart_{key}.py"
            assert (ROOT / script).is_file()
            assert f'python -m pip install "wetrain[{extra}]=={version}"\n  python {script}' in readme
            assert (ROOT / f"examples/protect_{key}.py").is_file()
            assert f'`python -m pip install "wetrain[{extra}]=={version}"` | `python examples/protect_{key}.py`' in readme


def test_readme_protect_snippet():
    torch = pytest.importorskip("torch")
    p = torch.nn.Parameter(torch.ones(()))
    opt = torch.optim.SGD([p], lr=0.1)
    scope = {"optimizer": opt}
    exec(snippet("wetrain.protect(optimizer"), scope)
    with scope["guard"] as guard:
        for value in [11, 1, 1, 1]:
            p.grad = torch.full_like(p, value)
            opt.step()
    assert guard.skipped == 1 and guard.committed == 3
    assert p.item() == pytest.approx(1 - 0.1 * (0.5 + 0.75 + 1))
