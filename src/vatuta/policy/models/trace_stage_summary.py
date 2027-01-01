"""Compact summary of one stage inside an invocation trace."""

from typing import Any

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel


class TraceStageSummary(PolicyModel):
    """Token-efficient summary of a single `TraceStage` without bulky payloads."""

    omit_when_none = ("context",)

    name: str = Field(..., description="Stage name.")
    status: str = Field(..., description="`running`, `ok`, or `error`.")
    duration_ms: float = Field(..., description="Stage duration in milliseconds.")
    llm_call_count: int = Field(default=0, description="Number of recorded LLM calls in this stage.")
    context: dict[str, Any] | None = Field(default=None, description="Safe stage identifiers such as `control_id`.")
    errors: list[dict[str, Any]] = Field(default_factory=list, description="Sanitized errors recorded in this stage.")
