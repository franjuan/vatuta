"""Readiness and safeguard status of one MCP evidence server."""

from typing import Literal

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.models.source_tool_status import SourceToolStatus


class SourceServerStatus(PolicyModel):
    """Offline and optional live probe status for one configured policy evidence MCP server."""

    omit_when_none = ("transport", "target", "safeguard_error", "probe_error")

    server: str = Field(..., description="MCP server key.")
    configured: bool = Field(..., description="True when the server exists in `mcp_servers`.")
    transport: Literal["docker_stdio", "streamable_http"] | None = Field(
        default=None, description="Configured MCP transport."
    )
    target: str | None = Field(default=None, description="Sanitized container image or HTTP endpoint URL.")
    ready: bool = Field(..., description="True when configured, safeguards pass, and required env vars are present.")
    safeguard_error: str | None = Field(default=None, description="First safeguard failure message, if any.")
    required_env: list[str] = Field(default_factory=list, description="Required host environment variable names.")
    missing_env: list[str] = Field(default_factory=list, description="Required host env vars currently unset or empty.")
    local_control_count: int = Field(default=0, description="Number of local controls referencing this server.")
    tools: list[SourceToolStatus] = Field(default_factory=list, description="Configured policy evidence tools.")
    probe_error: str | None = Field(default=None, description="Sanitized live `--probe` connection failure, if any.")
