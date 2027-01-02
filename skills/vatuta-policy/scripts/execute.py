#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "vatuta>=0.7.0,<1.0",
# ]
# ///
"""Delegate to the shared policy execution command."""

from vatuta.client.policy_scripts import run

run("execute")
