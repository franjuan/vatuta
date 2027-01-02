"""Stage-filtered response model for `vatuta policy trace --stage`."""

from typing import Literal

from pydantic import Field

from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.models.trace_stage import TraceStage


class TraceStageResult(PolicyModel):
    """Sanitized stage detail projection for a specific stage name in an invocation trace."""

    invocation_id: str = Field(..., description="Target invocation ID.")
    operation: Literal["construction", "execution"] = Field(..., description="Resolved trace kind.")
    uri: str = Field(..., description="Canonical `vatuta://traces/policy/...` URI.")
    created_at: str = Field(..., description="UTC ISO-8601 creation time.")
    stage_filter: str = Field(..., description="Requested stage name filter.")
    stages: list[TraceStage] = Field(default_factory=list, description="Matching sanitized stages.")
    errors: list[ErrorDetail] = Field(default_factory=list, description="Trace lookup errors, if any.")
