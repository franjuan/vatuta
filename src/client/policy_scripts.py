"""Shared entry point for the policy Agent Skill scripts."""

import sys


def run(command: str) -> None:
    """Delegate the script arguments to the matching policy CLI command."""
    from src.client.client import app

    app(args=["policy", command, *sys.argv[1:]])
