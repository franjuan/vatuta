"""Result of `PolicyService.create`."""

from pydantic import Field, model_validator

from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_model import PolicyModel


class PolicyCreateResult(PolicyModel):
    """Complete generated controls on success; `controls: []` on any failure."""

    invocation_id: str = Field(..., description="ID of the invocation that started this creation run.")
    controls: list[ControlDefinition] = Field(default_factory=list, description="Complete generated controls.")
    errors: list[ErrorDetail] = Field(default_factory=list, description="Creation errors; empty on success.")

    @model_validator(mode="after")
    def _all_or_nothing(self) -> "PolicyCreateResult":
        if self.controls and self.errors:
            raise ValueError("Creation cannot return controls alongside errors.")
        return self
