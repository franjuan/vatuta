"""Response model for `vatuta policy sources`."""

from pydantic import Field

from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.models.source_server_status import SourceServerStatus


class PolicySourcesResult(PolicyModel):
    """Catalog of configured MCP evidence servers, tool authorization status, and optional live schemas."""

    controls_directory: str = Field(..., description="Resolved local controls directory inspected for usage counts.")
    ready_servers: int = Field(default=0, description="Count of servers ready for evidence collection.")
    total_servers: int = Field(default=0, description="Total policy evidence servers inspected.")
    probed: bool = Field(default=False, description="True when `--probe` queried live MCP servers.")
    servers: list[SourceServerStatus] = Field(default_factory=list, description="Ordered per-server status entries.")
    errors: list[ErrorDetail] = Field(default_factory=list, description="Request or live probe errors.")
