"""WeTrain CLI — decomposed into focused sub-modules.

- ``parser``: Argument parser construction and sub-command wiring
- ``handlers``: Sub-command handler functions
- ``helpers``: Utility functions (factory loading, snapshot building, JSON output)
"""

import sys
from typing import cast

from .parser import build_parser

__all__ = ["build_parser", "main"]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = sys.argv[1:] if argv is None else argv
    if not arguments or arguments == ["demo"]:
        arguments = [*arguments, "--help"]
    args = parser.parse_args(arguments)
    return cast(int, args.handler(args))
