"""MCP call bindings selected during Phase A."""

from pydantic import Field

from vatuta.policy.models.argument_binding import ArgumentBinding
from vatuta.policy.models.policy_model import PolicyModel


class EvidenceDraft(PolicyModel):
    """Named evidence call before completeness and trace paths are authored."""

    name: str = Field(..., min_length=1, description="Evidence name, unique inside the control.")
    server: str = Field(..., min_length=1, description="Configured MCP server name.")
    tool: str = Field(..., min_length=1, description="Read-only MCP tool name.")
    arguments: dict[str, ArgumentBinding] = Field(default_factory=dict, description="Argument bindings by name.")
