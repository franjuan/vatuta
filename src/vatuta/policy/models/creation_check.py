"""Creation-time check summary stored in a control."""

from typing import ClassVar, Literal, Optional

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel


class CreationCheck(PolicyModel):
    """Result of the live trial performed at creation."""

    omit_when_none: ClassVar[tuple[str, ...]] = ("outcome",)

    trial: Literal["skipped", "passed"] = Field(..., description="Live trial state.")
    criterion_executed: bool = Field(..., description="Whether the live trial evaluated the criterion.")
    outcome: Optional[Literal["NOT_APPLICABLE"]] = Field(default=None, description="Live selection outcome.")
