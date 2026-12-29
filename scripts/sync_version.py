"""Check that the package and public release documentation agree with pyproject.toml."""

import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
version = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(), re.M)[1]
for path, expected in [
    ("src/wetrain/__init__.py", f'__version__ = "{version}"'),
    ("README.md", f"| Version | v{version} |"),
    ("README.zh-CN.md", f"| 版本 | v{version} |"),
    ("docs/API_REFERENCE.md", f"Version: {version}"),
    ("RELEASE_NOTES.md", f"# WeTrain v{version}"),
    ("RELEASE_NOTES.zh-CN.md", f"# WeTrain v{version}"),
]:
    if expected not in (root / path).read_text(encoding="utf-8"):
        raise SystemExit(f"{path} disagrees with version {version}")
print(f"WeTrain {version}")
