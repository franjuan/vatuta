"""One stage record inside an invocation trace."""

from typing import Any

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel


class TraceStage(PolicyModel):
    """Stage name, status, timing, inputs, outputs, and LLM call samples."""

    name: str = Field(..., description="Stage name, for example `E1` or `check_rule_selection`.")
    status: str = Field(..., description="`running`, `ok`, or `error`.")
    started_at: str = Field(..., description="UTC ISO-8601 start time.")
    duration_ms: float = Field(..., description="Stage duration in milliseconds.")
    input: Any = Field(default=None, description="Sanitized stage input.")
    output: Any = Field(default=None, description="Sanitized stage output.")
    errors: list[dict[str, Any]] = Field(default_factory=list, description="Errors recorded in the stage.")
    llm_calls: list[dict[str, Any]] = Field(default_factory=list, description="Prompt/response samples.")
