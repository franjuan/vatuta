"""Response model for `vatuta policy doctor`."""

from typing import Literal

from pydantic import Field

from vatuta.policy.models.doctor_check_item import DoctorCheckItem
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_model import PolicyModel


class PolicyDoctorResult(PolicyModel):
    """Structured pre-flight health report for Vatuta policy configuration, storage, LLMs, and MCP sources."""

    status: Literal["ok", "degraded", "error"] = Field(..., description="Aggregate readiness status.")
    live_checked: bool = Field(default=False, description="True when `--live` probed MCP/LLM endpoints.")
    paths: dict[str, str] = Field(default_factory=dict, description="Effective resolved config, controls, and traces.")
    checks: list[DoctorCheckItem] = Field(default_factory=list, description="Ordered pre-flight diagnostic checks.")
    errors: list[ErrorDetail] = Field(default_factory=list, description="Errors mapping failing checks for exit codes.")
