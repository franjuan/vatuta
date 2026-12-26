"""Result of `PolicyService.execute`."""

from pydantic import Field

from src.policy.models.control_result import ControlResult
from src.policy.models.error_detail import ErrorDetail
from src.policy.models.policy_model import PolicyModel


class PolicyExecuteResult(PolicyModel):
    """Per-control results plus request-level errors."""

    invocation_id: str = Field(..., description="ID of the invocation that started this execution run.")
    results: list[ControlResult] = Field(default_factory=list, description="Per-control results.")
    errors: list[ErrorDetail] = Field(default_factory=list, description="Request-level or invocation-level errors.")
