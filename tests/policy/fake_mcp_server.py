"""Hermetic MCP server double shaped like the SDK results (no Docker, no network)."""

import json
from pathlib import Path
from typing import Any, Optional, cast

from dspy import Prediction
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "policy"
REFERENCE_SCHEMAS: dict[str, dict[str, Any]] = {
    "reference_prs": {
        "type": "object",
        "properties": {"repository": {"type": "string"}, "assignee": {"type": "string"}},
        "oneOf": [{"required": ["repository"]}, {"required": ["assignee"]}],
    },
    "reference_issues": {
        "type": "object",
        "properties": {"project": {"type": "string"}, "key": {"type": "string"}},
        "oneOf": [{"required": ["project"]}, {"required": ["key"]}],
    },
}


def draft_evidence(control: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the tool bindings that Phase A authors."""
    return [
        {key: item[key] for key in ("name", "server", "tool", "arguments") if key in item}
        for item in control["evidence"]
    ]


def completeness_prediction(control: dict[str, Any]) -> Prediction:
    """Return the evidence completeness checks and cases that Phase B authors."""
    checks = {
        item["name"]: {
            key: item[key] for key in ("complete_when", "trace_safe_text_paths", "trace_redact_paths") if key in item
        }
        for item in control["evidence"]
    }
    return Prediction(
        evidence_checks=checks,
        completeness_tests=control["test_cases"]["completeness_tests"],
    )


def selection_prediction(control: dict[str, Any]) -> Prediction:
    """Return the selection and selection cases that Phase B authors."""
    return Prediction(
        selection=control["selection"],
        selection_tests=control["test_cases"]["selection_tests"],
    )


def reference_payloads() -> dict[str, Any]:
    """Load the canonical reference evidence (PRs 101, 102, 103)."""
    return cast(dict[str, Any], json.loads((FIXTURES / "reference_evidence.json").read_text(encoding="utf-8")))


class FakeMCPServer:
    """Async double of `vatuta.mcp.server.MCPServer` that records every interaction.

    Set `fail_calls` to a mapping `tool -> "unavailable" | "timeout" | "tool_error" | "text" | "prose"` to simulate
    failures. Class-level `registry` collects instances so tests can assert zero external calls.
    """

    registry: list["FakeMCPServer"] = []

    def __init__(
        self, config: Any, payloads: Optional[dict[str, Any]] = None, fail_calls: Optional[dict[str, str]] = None
    ):
        """Create the double.

        Args:
            config: The `MCPContainerConfig` the real server would receive.
            payloads: Tool name -> structured payload (defaults to the reference evidence).
            fail_calls: Tool name -> failure mode.
        """
        self.config = config
        self.payloads = payloads if payloads is not None else reference_payloads()
        self.fail_calls = fail_calls or {}
        self.started = 0
        self.stopped = 0
        self.listed = 0
        self.calls: list[tuple[str, dict[str, Any]]] = []
        FakeMCPServer.registry.append(self)

    async def start(self) -> None:
        """Record a start; raise when the config name is `down`."""
        self.started += 1
        if "start" in self.fail_calls:
            raise ConnectionError("connection refused")

    async def stop(self) -> None:
        """Record a stop."""
        self.stopped += 1

    async def __aenter__(self) -> "FakeMCPServer":
        """Start the double."""
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Stop the double."""
        await self.stop()

    async def list_tools(self) -> ListToolsResult:
        """Return reference tools with their input schemas."""
        self.listed += 1
        tools = [Tool(name=name, inputSchema=schema) for name, schema in REFERENCE_SCHEMAS.items()]
        return ListToolsResult(tools=tools)

    async def call_tool(self, name: str, arguments: Optional[dict[str, Any]] = None) -> CallToolResult:
        """Record the call and return a payload or simulate a failure."""
        self.calls.append((name, dict(arguments or {})))
        mode = self.fail_calls.get(name)
        if mode == "unavailable":
            raise ConnectionError("transport closed")
        if mode == "timeout":
            raise RuntimeError(f"Tool '{name}' execution timed out after 60 seconds.")
        if mode == "tool_error":
            return CallToolResult(content=[TextContent(type="text", text="boom")], isError=True)
        if mode == "text":
            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps(self.payloads[name]))], isError=False
            )
        if mode == "prose":
            return CallToolResult(content=[TextContent(type="text", text="Here are your results")], isError=False)
        return CallToolResult(content=[], structuredContent=self.payloads[name], isError=False)

    @classmethod
    def total_calls(cls) -> int:
        """Return the number of tool calls across all instances."""
        return sum(len(server.calls) for server in cls.registry)

    @classmethod
    def reset(cls) -> None:
        """Forget all instances."""
        cls.registry = []
