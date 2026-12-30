"""Tests for acquisition of read-only MCP evidence."""

import asyncio
import logging
from typing import Any

import pytest
from mcp.types import CallToolResult

from tests.policy.fake_mcp_server import FakeMCPServer, reference_payloads
from vatuta.mcp.config import MCPContainerConfig
from vatuta.policy.config import PolicyConfig
from vatuta.policy.evidence import EvidenceCollector
from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.evidence_response import extract_payload, normalize_json
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.evidence_declaration import EvidenceDeclaration
from vatuta.policy.safe_stderr_sink import SafeStderrSink
from vatuta.policy.server_unavailable_error import ServerUnavailableError


def declaration(complete_when: str = "data.complete = true") -> EvidenceDeclaration:
    """Build a reference evidence declaration."""
    return EvidenceDeclaration.model_validate(
        {
            "name": "prs",
            "server": "reference",
            "tool": "reference_prs",
            "complete_when": complete_when,
            "arguments": {"repository": {"parameter": "repository"}},
        }
    )


def test_reuses_cached_evidence_and_closes_server(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Identical calls share a response and close the invocation-owned server."""

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, FakeMCPServer) as collector:
            first = await collector.acquire(declaration(), {"repository": "example/project"})
            first["items"].clear()
            second = await collector.acquire(declaration(), {"repository": "example/project"})
            assert len(second["items"]) == 3
            await collector.acquire(declaration(), {"repository": "another/project"})
        server = FakeMCPServer.registry[0]
        assert server.started == server.stopped == 1
        assert len(server.calls) == 2

    asyncio.run(run())


@pytest.mark.parametrize("value", [{1: "bad"}, float("nan"), {"value": float("inf")}, object(), (1, 2)])
def test_invalid_json_payloads_rejected(value: Any) -> None:
    """MCP values must be finite JSON with string object keys."""
    with pytest.raises(EvidenceError):
        normalize_json(value)


def test_cyclic_python_values_are_rejected() -> None:
    """Cyclic objects cannot cause unbounded recursion during evidence validation."""
    value: list[Any] = []
    value.append(value)
    with pytest.raises(EvidenceError):
        normalize_json(value)


def test_model_projection_removes_scripts_without_changing_original() -> None:
    """Sanitization modifies only the model projection and leaves plain text unchanged."""
    from vatuta.policy.semantic import _sanitize

    evidence = {"html": "<p>Safe<script>danger()</script></p>", "text": "literal < 5", "nested": ["plain"]}
    projected = _sanitize(evidence)
    assert projected == {"html": "<p>Safe</p>", "text": "literal < 5", "nested": ["plain"]}
    assert "<script>" in evidence["html"]


def test_structured_response_takes_precedence() -> None:
    """Structured content is used even when a text block is also present."""
    from mcp.types import CallToolResult, TextContent

    response = CallToolResult(
        content=[TextContent(type="text", text='{"value": "text"}')], structuredContent={"value": "structured"}
    )
    assert extract_payload(response) == {"value": "structured"}


def test_structured_result_json_string_is_unwrapped() -> None:
    """A FastMCP `{"result": "<json>"}` wrapper is parsed into a JSON object."""
    from mcp.types import CallToolResult

    response = CallToolResult(content=[], structuredContent={"result": '{"total": -1, "issues": [{"key": "PAY-1"}]}'})
    assert extract_payload(response) == {"total": -1, "issues": [{"key": "PAY-1"}]}


def test_subprocess_diagnostics_never_log_content(caplog: pytest.LogCaptureFixture) -> None:
    """The policy stderr sink reports status without subprocess secrets."""
    sink = SafeStderrSink(logging.getLogger("external.mcp.reference"))
    with caplog.at_level(logging.INFO):
        sink.write("private credential value")
    assert "private credential value" not in caplog.text
    assert "content suppressed" in caplog.text


def test_policy_stderr_sink_uses_policy_logger() -> None:
    """Policy-owned MCP diagnostics inherit the policy stderr routing."""
    from vatuta.policy.evidence import _policy_stderr

    sink = _policy_stderr(logging.getLogger("external.mcp.reference"))
    assert sink.logger.name == "vatuta.policy.external.mcp.reference"


@pytest.mark.parametrize("mode,valid", [("text", True), ("prose", False)])
def test_mcp_text_response_requires_json(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig], mode: str, valid: bool
) -> None:
    """A single JSON text block is accepted, while prose is rejected."""

    def factory(config: MCPContainerConfig) -> FakeMCPServer:
        return FakeMCPServer(config, fail_calls={"reference_prs": mode})

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, factory) as collector:
            if valid:
                result = await collector.acquire(declaration(), {"repository": "example/project"})
                assert len(result["items"]) == 3
            else:
                with pytest.raises(EvidenceError, match="EVIDENCE_INVALID_RESPONSE"):
                    await collector.acquire(declaration(), {"repository": "example/project"})

    asyncio.run(run())


@pytest.mark.parametrize(
    "field,value",
    [("allowed_tools", None), ("user", "root"), ("cap_drop", []), ("read_only", False), ("memory", "0"), ("cpus", "0")],
)
def test_unsafe_launch_configurations_rejected(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig], field: str, value: Any
) -> None:
    """Unsafe container settings cannot start an evidence server."""
    setattr(mcp_servers["reference"], field, value)

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, FakeMCPServer) as collector:
            with pytest.raises(EvidenceError):
                await collector.acquire(declaration(), {"repository": "example/project"})
        assert not FakeMCPServer.registry

    asyncio.run(run())


def test_docker_execution_defaults_to_isolated_read_only_container(mcp_servers: dict[str, MCPContainerConfig]) -> None:
    """Docker arguments enforce the configured process and resource safeguards."""
    from vatuta.mcp.server import build_docker_mcp_params

    config = mcp_servers["reference"]
    args = build_docker_mcp_params(config, config.image).args
    assert "--network=none" in args and "--read-only" in args
    assert "--user=1000:1000" in args and "--cap-drop=ALL" in args
    assert "--memory=128m" in args and "--cpus=0.25" in args
    approved = config.model_copy(update={"allow_network": True})
    assert "--network=none" not in build_docker_mcp_params(approved, approved.image).args


def test_rejects_untrusted_server_before_launch(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """Launch safeguards are validated before starting MCP."""

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, FakeMCPServer) as collector:
            mcp_servers["reference"].image = "example:latest"
            with pytest.raises(EvidenceError):
                await collector.acquire(declaration(), {"repository": "example/project"})
        assert FakeMCPServer.registry == []

    asyncio.run(run())


def test_tool_denied_by_policy_even_when_server_allows_it(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A command needs an exact entry in the evidence catalog."""
    policy_config.evidence_tools["reference"] = ["reference_.*"]

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, FakeMCPServer) as collector:
            with pytest.raises(EvidenceError, match="EVIDENCE_SERVER_NOT_ALLOWED"):
                await collector.acquire(declaration(), {"repository": "example/project"})
        assert FakeMCPServer.registry == []

    asyncio.run(run())


def test_live_schema_accepts_an_assignee_binding_and_rejects_bad_types(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """The live MCP schema validates the argument object for each query."""
    by_assignee = declaration().model_dump(mode="json")
    by_assignee["arguments"] = {"assignee": {"literal": "reviewer"}}

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, FakeMCPServer) as collector:
            with pytest.raises(EvidenceError, match="EVIDENCE_INVALID_ARGUMENTS"):
                await collector.acquire(declaration(), {"repository": 42})
            assert FakeMCPServer.total_calls() == 0
            await collector.acquire(EvidenceDeclaration.model_validate(by_assignee), {})
        assert FakeMCPServer.registry[0].calls == [("reference_prs", {"assignee": "reviewer"})]

    asyncio.run(run())


def test_cache_rechecks_completeness_using_arguments_and_response(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """One MCP response can be complete for one declaration and incomplete for another."""
    arguments = {"repository": "example/project"}

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, FakeMCPServer) as collector:
            accepted = declaration('arguments.repository = "example/project" and response.isError = false')
            await collector.acquire(accepted, arguments)
            with pytest.raises(EvidenceError, match="EVIDENCE_INCOMPLETE"):
                await collector.acquire(declaration("$count(data.items) = 4"), arguments)
        assert FakeMCPServer.total_calls() == 1

    asyncio.run(run())


def test_issue_lookup_and_listing_apply_different_completeness_rules(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A found issue and a complete empty list are usable, but a partial page fails."""
    base = {"name": "issues", "server": "reference", "tool": "reference_issues"}
    lookup = EvidenceDeclaration.model_validate(
        {**base, "arguments": {"key": {"literal": "EXAMPLE-1"}}, "complete_when": "data.key = arguments.key"}
    )
    listing = EvidenceDeclaration.model_validate(
        {
            **base,
            "arguments": {"project": {"parameter": "project"}},
            "complete_when": "data.total = $count(data.items) and data.next_page = null",
        }
    )

    responses = reference_payloads()["issue_queries"]

    class IssueServer(FakeMCPServer):
        async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
            if arguments and "key" in arguments:
                data = responses["by_key"]
            elif arguments and arguments.get("project") == "EMPTY":
                data = responses["empty_project"]
            else:
                data = responses["partial_project"]
            self.payloads[name] = data
            return await super().call_tool(name, arguments)

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, IssueServer) as collector:
            assert (await collector.acquire(lookup, {}))["key"] == "EXAMPLE-1"
            assert (await collector.acquire(listing, {"project": "EMPTY"}))["items"] == []
            with pytest.raises(EvidenceError, match="EVIDENCE_INCOMPLETE"):
                await collector.acquire(listing, {"project": "EXAMPLE"})

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure,exception",
    [("tool_error", EvidenceError), ("timeout", ServerUnavailableError), ("unavailable", ServerUnavailableError)],
)
def test_tool_failure_and_unavailable_server_are_distinct(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig], failure: str, exception: type[Exception]
) -> None:
    """Tool failures affect a control; transport failures stop the invocation."""

    def factory(config: MCPContainerConfig) -> FakeMCPServer:
        return FakeMCPServer(config, fail_calls={"reference_prs": failure})

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, factory) as collector:
            with pytest.raises(exception):
                await collector.acquire(declaration(), {"repository": "example/project"})
        assert FakeMCPServer.registry[0].stopped == 1

    asyncio.run(run())


def test_connection_failure_cleans_up_and_reports_unavailability(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A failed server startup is classified as unavailability and cleaned up."""

    def factory(config: MCPContainerConfig) -> FakeMCPServer:
        return FakeMCPServer(config, fail_calls={"start": "unavailable"})

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, factory) as collector:
            with pytest.raises(ServerUnavailableError):
                await collector.acquire(declaration(), {"repository": "example/project"})
        assert FakeMCPServer.registry[0].stopped == 1
        assert FakeMCPServer.total_calls() == 0

    asyncio.run(run())


@pytest.mark.parametrize("complete", [False, None, "true", 1])
def test_incomplete_evidence_is_rejected(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig], complete: Any
) -> None:
    """Only a strict true completeness result permits evidence to be used."""

    def factory(config: MCPContainerConfig) -> FakeMCPServer:
        return FakeMCPServer(config, payloads={"reference_prs": {"complete": complete}})

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, factory) as collector:
            with pytest.raises(EvidenceError) as exc:
                await collector.acquire(declaration("data.complete"), {"repository": "example/project"})
            assert ("incomplete" if complete is False else "unknown") in exc.value.message

    asyncio.run(run())


def test_argument_bindings_preserve_null_and_omit_missing() -> None:
    """Absent optional parameters are omitted while explicit null remains present."""
    from vatuta.policy.evidence import _arguments

    evidence = EvidenceDeclaration.model_validate(
        {
            "name": "x",
            "complete_when": "true",
            "server": "s",
            "tool": "t",
            "arguments": {
                "missing": {"parameter": "missing"},
                "null": {"parameter": "null"},
                "literal": {"literal": None},
            },
        }
    )
    assert _arguments(evidence, {"null": None}) == {"null": None, "literal": None}


def test_live_schema_rechecked_before_each_uncached_call(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig]
) -> None:
    """A tool that changes its live input contract cannot receive invalid arguments."""
    from mcp.types import ListToolsResult, Tool

    class ChangedSchemaServer(FakeMCPServer):
        async def list_tools(self) -> ListToolsResult:
            """Return a schema incompatible with the configured profile."""
            return ListToolsResult(
                tools=[Tool(name="reference_prs", inputSchema={"type": "object", "required": ["new"]})]
            )

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, ChangedSchemaServer) as collector:
            with pytest.raises(EvidenceError):
                await collector.acquire(declaration(), {"repository": "example/project"})
        assert FakeMCPServer.total_calls() == 0
        assert FakeMCPServer.registry[0].stopped == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "https://example.test/schema.json"},
        {"$dynamicRef": "https://example.test/schema.json"},
        {"$ref": "#/$defs/missing"},
        {"type": "invalid"},
    ],
)
def test_rejects_untrusted_live_tool_schema(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig], schema: dict[str, Any]
) -> None:
    """Invalid or externally referenced live schemas are rejected before tool invocation."""
    from mcp.types import ListToolsResult, Tool

    class UntrustedSchemaServer(FakeMCPServer):
        async def list_tools(self) -> ListToolsResult:
            """Return an untrusted live schema."""
            return ListToolsResult(tools=[Tool(name="reference_prs", inputSchema=schema)])

    async def run() -> None:
        async with EvidenceCollector(policy_config, mcp_servers, UntrustedSchemaServer) as collector:
            with pytest.raises(EvidenceError, match="EVIDENCE_INVALID_ARGUMENTS"):
                await collector.acquire(declaration(), {"repository": "example/project"})
        assert FakeMCPServer.total_calls() == 0

    asyncio.run(run())


def test_cleanup_failure_does_not_mask_failure_or_expose_diagnostics(
    policy_config: PolicyConfig, mcp_servers: dict[str, MCPContainerConfig], caplog: pytest.LogCaptureFixture
) -> None:
    """Failure to stop a server preserves the tool error and suppresses raw diagnostics."""

    class BrokenStopServer(FakeMCPServer):
        async def stop(self) -> None:
            """Simulate a cleanup failure containing sensitive content."""
            raise RuntimeError("private cleanup detail")

    def factory(config: MCPContainerConfig) -> FakeMCPServer:
        return BrokenStopServer(config, fail_calls={"reference_prs": "tool_error"})

    async def run() -> None:
        with pytest.raises(EvidenceError, match="EVIDENCE_TOOL_ERROR"):
            async with EvidenceCollector(policy_config, mcp_servers, factory) as collector:
                await collector.acquire(declaration(), {"repository": "example/project"})

    asyncio.run(run())
    assert "cleanup failed" in caplog.text
    assert "private cleanup detail" not in caplog.text


def test_http_mcp_launch_safeguards_and_httpx_unavailability() -> None:
    """HTTP MCP servers enforce allowlist/URL safeguards and classify transport errors."""
    import httpx

    from vatuta.mcp.config import MCPHttpConfig
    from vatuta.policy.launch_safeguards import check_launch_safeguards
    from vatuta.policy.mcp_failures import is_unavailable

    valid_http = MCPHttpConfig(name="remote", url="https://mcp.example.com/mcp", allowed_tools=["^reference_prs$"])
    check_launch_safeguards(valid_http, "reference_prs")
    with pytest.raises(EvidenceError, match="EVIDENCE_SERVER_NOT_ALLOWED"):
        check_launch_safeguards(valid_http, "other_tool")

    no_allowlist = MCPHttpConfig(name="open", url="http://127.0.0.1:8000/mcp", allowed_tools=None)
    with pytest.raises(EvidenceError, match="allowed_tools"):
        check_launch_safeguards(no_allowlist, "reference_prs")

    assert is_unavailable(httpx.ConnectError("connection refused")) is True
    assert is_unavailable(httpx.ReadTimeout("timed out")) is True


def test_policy_execute_works_with_http_mcp_without_docker(
    reference_control: ControlDefinition, policy_config: PolicyConfig
) -> None:
    """PolicyService.execute runs cleanly against an HTTP MCP server without invoking Docker."""
    from vatuta.mcp.config import MCPHttpConfig
    from vatuta.policy.models.policy_execute_request import PolicyExecuteRequest
    from vatuta.policy.service import PolicyService

    http_servers = {
        "reference": MCPHttpConfig(
            name="reference",
            url="http://127.0.0.1:8080/mcp",
            allowed_tools=["^reference_prs$", "^reference_issues$"],
        )
    }
    service = PolicyService(policy_config, http_servers, server_factory=lambda cfg: FakeMCPServer(cfg))
    request = PolicyExecuteRequest(
        controls=[reference_control],
        parameters={"repository": "example/project", "project": "EXAMPLE"},
    )
    result = asyncio.run(service.execute(request))
    assert not result.errors
    assert len(result.results[0].subjects) == 2
    assert isinstance(FakeMCPServer.registry[0].config, MCPHttpConfig)
