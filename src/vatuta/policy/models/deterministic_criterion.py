"""Deterministic (CEL) criterion."""

from typing import Literal

from pydantic import Field, field_validator

from vatuta.policy.models.policy_model import PolicyModel


class DeterministicCriterion(PolicyModel):
    """CEL expression evaluated over `{subject, parameters}`."""

    mode: Literal["deterministic"] = Field(..., description='Discriminated by `mode` ("deterministic" or "llm").')
    expression: str = Field(..., min_length=1, description="CEL boolean expression over `subject` and `parameters`.")
    violation_message: str = Field(..., description="Format template explaining the violation and how to remediate it.")

    @field_validator("violation_message")
    @classmethod
    def _non_blank_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("violation_message must be a non-empty template.")
        return value
