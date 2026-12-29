"""WeTrain CLI — decomposed into focused sub-modules.

- ``parser``: Argument parser construction and sub-command wiring
- ``handlers``: Sub-command handler functions
- ``helpers``: Utility functions (factory loading, snapshot building, JSON output)
"""

from typing import cast

from .parser import build_parser

__all__ = ["build_parser", "main"]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cast(int, args.handler(args))
