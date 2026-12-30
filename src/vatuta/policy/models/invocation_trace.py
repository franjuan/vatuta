"""Sanitized diagnostic trace of one invocation."""

from typing import Literal

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.models.trace_stage import TraceStage


class InvocationTrace(PolicyModel):
    """Trace returned by `PolicyService.read_trace`."""

    invocation_id: str = Field(..., description="Invocation ID.")
    operation: Literal["construction", "execution"] = Field(..., description="Trace kind.")
    created_at: str = Field(..., description="UTC ISO-8601 creation time.")
    stages: list[TraceStage] = Field(default_factory=list, description="Ordered stage records.")
