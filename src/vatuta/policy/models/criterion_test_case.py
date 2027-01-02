"""Embedded unit test for a control criterion."""

from typing import Any, Literal

from pydantic import Field, model_validator

from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.subjects import has_valid_identity


class CriterionTestCase(PolicyModel):
    """One subject and its expected verdict."""

    description: str = Field(..., min_length=1, description="What the case demonstrates.")
    subject: dict[str, Any] = Field(..., description="Subject with non-whitespace `id` and `descriptive_id`.")
    parameters: dict[str, Any] = Field(default_factory=dict, description="Test parameter values.")
    expected_state: Literal["COMPLIANT", "NON_COMPLIANT"] = Field(..., description="Expected verdict.")

    @model_validator(mode="after")
    def _validate_subject(self) -> "CriterionTestCase":
        if not has_valid_identity(self.subject):
            raise ValueError("Subject needs non-whitespace string 'id' and 'descriptive_id'.")
        return self
