"""Embedded unit test for a control selection expression."""

from typing import Any, ClassVar, Literal, Optional

from pydantic import Field, model_validator

from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.subjects import validate_subjects


class SelectionTestCase(PolicyModel):
    """Mock evidence plus expected subjects or `NOT_APPLICABLE`."""

    omit_when_none: ClassVar[tuple[str, ...]] = ("expected_outcome", "expected_subjects")

    description: str = Field(..., min_length=1, description="What the case demonstrates.")
    mock_evidence: dict[str, Any] = Field(..., description="Mock evidence keyed by declared evidence `name`.")
    parameters: dict[str, Any] = Field(default_factory=dict, description="Test parameter values.")
    expected_outcome: Optional[Literal["NOT_APPLICABLE"]] = Field(default=None, description="Empty selection.")
    expected_subjects: Optional[list[dict[str, Any]]] = Field(default=None, description="Expected subjects.")

    @model_validator(mode="after")
    def _validate_expectation(self) -> "SelectionTestCase":
        if (self.expected_outcome is None) == (self.expected_subjects is None):
            raise ValueError("Exactly one of expected_outcome or expected_subjects must be set.")
        _, errors = validate_subjects(self.expected_subjects or [])
        if errors:
            raise ValueError(f"{errors[0].code}: {errors[0].message}")
        return self
