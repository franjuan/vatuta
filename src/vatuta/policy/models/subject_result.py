"""Per-subject result."""

from typing import ClassVar, Literal, Optional

from pydantic import Field, field_validator, model_validator

from vatuta.policy.models.policy_model import PolicyModel


class SubjectResult(PolicyModel):
    """Evaluated subject."""

    omit_when_none: ClassVar[tuple[str, ...]] = ("violation_message",)

    id: str = Field(..., description="Non-empty technical subject ID.")
    descriptive_id: str = Field(..., description="Non-empty human-readable subject ID.")
    state: Literal["COMPLIANT", "NON_COMPLIANT", "ERROR"] = Field(..., description="Subject verdict.")
    violation_message: Optional[str] = Field(
        default=None, description="Explanation and remediation from the criterion template (NON_COMPLIANT only)."
    )

    @field_validator("id", "descriptive_id")
    @classmethod
    def _nonblank_identity(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Subject identifiers must not be blank.")
        return value

    @model_validator(mode="after")
    def _message_matches_state(self) -> "SubjectResult":
        if self.state == "NON_COMPLIANT":
            if self.violation_message is None or not self.violation_message.strip():
                raise ValueError("Non-compliant subjects require a non-empty violation message.")
        elif self.violation_message is not None:
            raise ValueError("Only non-compliant subjects can include a violation message.")
        return self
