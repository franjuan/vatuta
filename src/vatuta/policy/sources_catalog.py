"""Offline catalog and optional live probe of configured MCP evidence sources."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Optional

from vatuta.mcp.config import MCPContainerConfig, MCPHttpConfig, MCPServerConfig
from vatuta.mcp.server import MCPServer
from vatuta.policy.config import PolicyConfig
from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.files import query_controls
from vatuta.policy.launch_safeguards import check_launch_safeguards
from vatuta.policy.models.client_control_query import ClientControlQuery
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_sources_result import PolicySourcesResult
from vatuta.policy.models.source_server_status import SourceServerStatus
from vatuta.policy.models.source_tool_status import SourceToolStatus
from vatuta.policy.semantic import _sanitize
from vatuta.policy.trace import redact_text


def required_server_env_vars(server: MCPServerConfig) -> list[str]:
    """Return sorted host environment variable names required by an MCP server without reading values."""
    names: set[str] = set()
    if isinstance(server, MCPHttpConfig):
        if server.bearer_token_env:
            names.add(server.bearer_token_env)
        names.update(server.headers_from_env.values())
    elif isinstance(server, MCPContainerConfig):
        names.update(server.env_passthrough)
    return sorted(names)


def missing_server_env_vars(server: MCPServerConfig) -> tuple[list[str], list[str]]:
    """Return `(required_env, missing_env)` checking only non-empty presence in `os.environ`."""
    required = required_server_env_vars(server)
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    return required, missing


def server_target_label(server: MCPServerConfig) -> str:
    """Return a non-secret display target for an MCP server (image digest or endpoint URL)."""
    if isinstance(server, MCPHttpConfig):
        return server.url
    return server.image


def _count_local_controls_by_server(controls_dir: Path, server_names: set[str]) -> dict[str, int]:
    counts: dict[str, int] = dict.fromkeys(server_names, 0)
    if not controls_dir.is_dir():
        return counts
    try:
        loaded = query_controls(controls_dir, ClientControlQuery(projection=["full"]))
    except Exception:
        return counts
    for control in loaded.controls:
        referenced = {
            ev.get("server")
            for ev in control.get("evidence", [])
            if isinstance(ev, dict) and isinstance(ev.get("server"), str)
        }
        for name in referenced:
            if name in counts:
                counts[name] += 1
    return counts


def _evaluate_server_tools(
    server: MCPServerConfig,
    tool_names: list[str],
) -> tuple[list[SourceToolStatus], Optional[str]]:
    statuses: list[SourceToolStatus] = []
    first_error: Optional[str] = None
    for tool_name in tool_names:
        try:
            check_launch_safeguards(server, tool_name)
            statuses.append(SourceToolStatus(name=tool_name, authorized=True))
        except EvidenceError as exc:
            reason = redact_text(exc.message)
            statuses.append(SourceToolStatus(name=tool_name, authorized=False, reason=reason))
            if first_error is None:
                first_error = reason
    return statuses, first_error


def _build_offline_server_status(
    server_name: str,
    server: Optional[MCPServerConfig],
    tool_names: list[str],
    local_count: int,
) -> SourceServerStatus:
    if server is None:
        return SourceServerStatus(
            server=server_name,
            configured=False,
            ready=False,
            safeguard_error=f"MCP server '{server_name}' is listed in policy.evidence_tools but not in mcp_servers.",
            local_control_count=local_count,
            tools=[
                SourceToolStatus(name=t, authorized=False, reason="Server not configured in mcp_servers.")
                for t in tool_names
            ],
        )
    required_env, missing_env = missing_server_env_vars(server)
    tools, safeguard_error = _evaluate_server_tools(server, tool_names)
    ready = bool(tools) and all(t.authorized for t in tools) and not missing_env
    if not tools and safeguard_error is None:
        safeguard_error = "No policy evidence tools are configured for this server."
    return SourceServerStatus(
        server=server_name,
        configured=True,
        transport=server.transport,
        target=server_target_label(server),
        ready=ready,
        safeguard_error=safeguard_error,
        required_env=required_env,
        missing_env=missing_env,
        local_control_count=local_count,
        tools=tools,
    )


def _merge_live_tool_metadata(status: SourceServerStatus, live_tools: list[Any]) -> SourceServerStatus:
    by_name: dict[str, Any] = {getattr(tool, "name", ""): tool for tool in live_tools}
    updated: list[SourceToolStatus] = []
    for tool_status in status.tools:
        live = by_name.get(tool_status.name)
        if not tool_status.authorized or live is None:
            updated.append(tool_status)
            continue
        desc = getattr(live, "description", None)
        raw_schema = getattr(live, "inputSchema", None)
        updated.append(
            tool_status.model_copy(
                update={
                    "description": _sanitize(desc) if isinstance(desc, str) else None,
                    "input_schema": _sanitize(raw_schema) if isinstance(raw_schema, dict) else None,
                }
            )
        )
    return status.model_copy(update={"tools": updated})


async def _probe_single_server(
    status: SourceServerStatus,
    server: MCPServerConfig,
    server_factory: Callable[[Any], Any],
) -> tuple[SourceServerStatus, Optional[ErrorDetail]]:
    try:
        async with server_factory(server) as client:
            listed = await client.list_tools()
            live_tools = list(getattr(listed, "tools", []) or [])
        return _merge_live_tool_metadata(status, live_tools), None
    except Exception as exc:
        msg = redact_text(str(exc))
        err = ErrorDetail(
            code="EVIDENCE_UNAVAILABLE",
            stage="sources_probe",
            message=f"Live probe failed for server '{status.server}': {msg}",
        )
        return status.model_copy(update={"probe_error": msg}), err


async def collect_policy_sources(
    policy_config: PolicyConfig,
    mcp_servers: Mapping[str, MCPServerConfig],
    controls_dir: Path,
    probe: bool = False,
    server_filter: Optional[str] = None,
    server_factory: Callable[[Any], Any] = MCPServer,
) -> PolicySourcesResult:
    """Build an offline catalog of configured policy evidence sources with optional live MCP probing.

    Args:
        policy_config (PolicyConfig): Effective policy configuration.
        mcp_servers (Mapping[str, MCPServerConfig]): Configured MCP servers.
        controls_dir (Path): Resolved local controls directory for usage counts.
        probe (bool): When true, connect to each ready server and call `list_tools()`.
        server_filter (Optional[str]): Optional single server name filter.
        server_factory (Callable[[Any], Any]): MCP client constructor (overridable in tests).

    Returns:
        PolicySourcesResult: Structured server and tool readiness report.
    """
    evidence_tools = policy_config.evidence_tools
    all_names = sorted(evidence_tools)
    if server_filter is not None:
        if server_filter not in evidence_tools:
            filter_err = ErrorDetail(
                code="INVALID_REQUEST",
                stage="sources",
                message=f"Server '{server_filter}' is not configured in policy.evidence_tools.",
            )
            return PolicySourcesResult(controls_directory=str(controls_dir), probed=probe, errors=[filter_err])
        all_names = [server_filter]

    counts = _count_local_controls_by_server(controls_dir, set(all_names))
    servers: list[SourceServerStatus] = [
        _build_offline_server_status(name, mcp_servers.get(name), list(evidence_tools.get(name, [])), counts[name])
        for name in all_names
    ]
    errors: list[ErrorDetail] = []
    if probe:
        probed_servers: list[SourceServerStatus] = []
        for status in servers:
            cfg = mcp_servers.get(status.server)
            if not status.ready or cfg is None:
                probed_servers.append(status)
                continue
            updated, err = await _probe_single_server(status, cfg, server_factory)
            probed_servers.append(updated)
            if err is not None:
                errors.append(err)
        servers = probed_servers

    ready_count = sum(1 for item in servers if item.ready and item.probe_error is None)
    return PolicySourcesResult(
        controls_directory=str(controls_dir),
        ready_servers=ready_count,
        total_servers=len(servers),
        probed=probe,
        servers=servers,
        errors=errors,
    )


def format_sources_text(result: PolicySourcesResult) -> str:
    """Render `PolicySourcesResult` as concise plain text."""
    lines = [
        f"Policy evidence sources: {result.ready_servers}/{result.total_servers} ready "
        f"(controls_dir={result.controls_directory}, probed={result.probed})"
    ]
    for server in result.servers:
        state = "ready" if server.ready and not server.probe_error else "not-ready"
        transport = server.transport or "unconfigured"
        lines.append(
            f"  - {server.server} [{transport}] ({state}, controls={server.local_control_count}): "
            f"{', '.join(t.name for t in server.tools) or 'none'}"
        )
        if server.missing_env:
            lines.append(f"      missing env: {', '.join(server.missing_env)}")
        if server.safeguard_error:
            lines.append(f"      safeguard: {server.safeguard_error}")
        if server.probe_error:
            lines.append(f"      probe error: {server.probe_error}")
    for err in result.errors:
        lines.append(f"[{err.code}] {err.message}")
    return "\n".join(lines)
