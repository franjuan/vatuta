"""Authorization and schema status of one MCP evidence tool."""

from typing import Any

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel


class SourceToolStatus(PolicyModel):
    """Status and optional live metadata for a single configured evidence tool."""

    omit_when_none = ("reason", "description", "input_schema")

    name: str = Field(..., description="MCP tool name.")
    authorized: bool = Field(..., description="True when server launch safeguards and allowlists accept this tool.")
    reason: str | None = Field(default=None, description="Rejection reason when `authorized` is false.")
    description: str | None = Field(default=None, description="Sanitized tool description populated with `--probe`.")
    input_schema: dict[str, Any] | None = Field(default=None, description="Tool JSON Schema populated with `--probe`.")
