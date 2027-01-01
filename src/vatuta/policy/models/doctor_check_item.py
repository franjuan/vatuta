"""Single diagnostic check item emitted by `vatuta policy doctor`."""

from typing import Literal

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel


class DoctorCheckItem(PolicyModel):
    """Outcome and actionable remediation for one policy environment check."""

    omit_when_none = ("remediation",)

    id: str = Field(..., description="Stable check identifier.")
    category: Literal["config", "storage", "llm", "mcp", "live"] = Field(..., description="Check subsystem.")
    status: Literal["ok", "warning", "error"] = Field(..., description="Check severity outcome.")
    message: str = Field(..., description="Human- and agent-readable diagnostic summary.")
    remediation: str | None = Field(default=None, description="Concrete step to fix a warning or error.")
