"""Local search request over the control directory tree."""

from typing import Literal, Optional

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel

DEFAULT_PROJECTION = ["id", "description", "tags", "source", "parameters"]


class ClientControlQuery(PolicyModel):
    """Filters (AND across fields, OR within lists), projection, and merge switch."""

    ids: Optional[list[str]] = Field(default=None, description="Exact `control.id` or glob patterns (OR).")
    policy_ids: Optional[list[str]] = Field(default=None, description="Match `source.policy` (OR).")
    rule_ids: Optional[list[str]] = Field(default=None, description="Match `source.rule` (OR).")
    tags: Optional[list[str]] = Field(default=None, description="Controls containing any listed tag (OR).")
    evaluation_mode: Optional[Literal["deterministic", "llm"]] = Field(default=None, description="`criterion.mode`.")
    evidence_server: Optional[str] = Field(default=None, description="Match `evidence[].server`.")
    evidence_tool: Optional[str] = Field(default=None, description="Match `evidence[].tool`.")
    parameter_names: Optional[list[str]] = Field(default=None, description="Controls declaring any name (OR).")
    text_query: Optional[str] = Field(default=None, description="Case-insensitive match in description/excerpt.")
    files: Optional[list[str]] = Field(default=None, description="Specific `.yaml` paths in the root (OR).")
    glob: Optional[str] = Field(default=None, description="Glob over relative paths or bare file names.")
    projection: list[str] = Field(
        default_factory=lambda: list(DEFAULT_PROJECTION), description='Projected fields, or `["full"]`.'
    )
    include_merged_parameters: bool = Field(default=True, description="Compute `merged_parameters`.")
