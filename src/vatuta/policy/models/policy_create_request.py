"""Request for `PolicyService.create`."""

from typing import Optional

from pydantic import Field, field_validator

from vatuta.policy.models.policy_model import PolicyModel


class PolicyCreateRequest(PolicyModel):
    """Policy text plus optional context, tags, and trial settings."""

    policy_text: str = Field(..., min_length=1, description="Non-empty policy in plain text or Markdown.")
    policy_id: Optional[str] = Field(
        default=None, min_length=1, description="Identifier for `source.policy` and the control slug prefix."
    )
    construction_context: str = Field(default="", description="Context for tags, parameters, and trial values.")
    tags: list[str] = Field(default_factory=list, description="Explicit non-empty tags merged into every control.")
    trial_attempts: Optional[int] = Field(default=None, ge=0, description="Max live trial attempts (>= 0).")

    @field_validator("policy_text")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("policy_text must not be blank.")
        return value

    @field_validator("tags")
    @classmethod
    def _non_empty_tags(cls, tags: list[str]) -> list[str]:
        if any(not tag.strip() for tag in tags):
            raise ValueError("tags must be non-empty strings.")
        return tags
