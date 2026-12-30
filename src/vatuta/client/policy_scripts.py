"""Shared entry point for the policy Agent Skill scripts."""

import sys

_ROOT_VALUE_OPTIONS = ("--config", "--log-config", "--data")
_ROOT_FLAG_OPTIONS = ("--verbose",)


def split_root_options(argv: list[str]) -> tuple[list[str], list[str]]:
    """Separate Typer root options so they precede the `policy` subcommand."""
    root_args: list[str] = []
    sub_args: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in _ROOT_FLAG_OPTIONS:
            root_args.append(token)
            index += 1
        elif token in _ROOT_VALUE_OPTIONS and index + 1 < len(argv):
            root_args.extend([token, argv[index + 1]])
            index += 2
        elif any(token.startswith(f"{opt}=") for opt in _ROOT_VALUE_OPTIONS):
            root_args.append(token)
            index += 1
        else:
            sub_args.append(token)
            index += 1
    return root_args, sub_args


def run(command: str) -> None:
    """Delegate the script arguments to the matching policy CLI command."""
    from vatuta.client.client import app

    root_args, sub_args = split_root_options(sys.argv[1:])
    app(args=[*root_args, "policy", command, *sub_args])
