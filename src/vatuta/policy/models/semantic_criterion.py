"""Semantic (LLM) criterion."""

from typing import Literal

from pydantic import Field, field_validator

from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.pointers import validate_pointer


class SemanticCriterion(PolicyModel):
    """Natural-language condition evaluated by one singleton LLM call per subject."""

    mode: Literal["llm"] = Field(..., description='Discriminated by `mode` ("deterministic" or "llm").')
    condition: str = Field(..., min_length=1, description="Condition with optional `{{parameters.<name>}}` templates.")
    deterministic_insufficiency: str = Field(
        ..., min_length=1, description="Why deterministic logic cannot evaluate this rule."
    )
    subject_paths: list[str] = Field(
        ...,
        description="Required, non-empty list of distinct non-root RFC 6901 pointers relative to the subject.",
    )
    violation_message: str = Field(..., description="Format template explaining the violation and how to remediate it.")

    @field_validator("subject_paths")
    @classmethod
    def _validate_paths(cls, paths: list[str]) -> list[str]:
        if not paths:
            raise ValueError("subject_paths must not be empty.")
        if len(set(paths)) != len(paths):
            raise ValueError("subject_paths must be distinct.")
        for path in paths:
            validate_pointer(path)
        return paths

    @field_validator("violation_message")
    @classmethod
    def _non_blank_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("violation_message must be a non-empty template.")
        return value
