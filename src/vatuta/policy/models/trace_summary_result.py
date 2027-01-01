"""Summary response model for `vatuta policy trace`."""

from typing import Literal

from pydantic import Field

from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.models.trace_stage_summary import TraceStageSummary


class TraceSummaryResult(PolicyModel):
    """Compact, token-efficient summary of a sanitized policy invocation trace."""

    omit_when_none = ("operation", "uri", "created_at")

    invocation_id: str = Field(..., description="Target invocation ID.")
    operation: Literal["construction", "execution"] | None = Field(default=None, description="Resolved trace kind.")
    uri: str | None = Field(default=None, description="Canonical `vatuta://traces/policy/...` URI.")
    created_at: str | None = Field(default=None, description="UTC ISO-8601 creation time.")
    stage_count: int = Field(default=0, description="Total number of recorded stages.")
    error_count: int = Field(default=0, description="Number of stage-level errors recorded in the trace.")
    total_llm_calls: int = Field(default=0, description="Total LLM calls recorded across all stages.")
    stages: list[TraceStageSummary] = Field(default_factory=list, description="Ordered stage summaries.")
    errors: list[ErrorDetail] = Field(default_factory=list, description="Trace lookup or parsing errors.")
