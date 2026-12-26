"""Whole-value binding for an evidence argument."""

from typing import Any, ClassVar, Optional

from pydantic import Field, model_validator

from src.policy.evidence_error import EvidenceError
from src.policy.evidence_response import normalize_json
from src.policy.models.policy_model import PolicyModel


class ArgumentBinding(PolicyModel):
    """Either `{literal: <JSON>}` or `{parameter: <name>}` (whole-value binding, never both)."""

    omit_when_unset: ClassVar[tuple[str, ...]] = ("literal",)
    omit_when_none: ClassVar[tuple[str, ...]] = ("parameter",)

    literal: Optional[Any] = Field(default=None, description="Literal JSON value (an explicit null is allowed).")
    parameter: Optional[str] = Field(default=None, min_length=1, description="Declared parameter name to bind.")

    @property
    def has_literal(self) -> bool:
        """Whether a literal value was supplied."""
        return "literal" in self.model_fields_set

    @model_validator(mode="after")
    def _exactly_one(self) -> "ArgumentBinding":
        if self.has_literal == (self.parameter is not None):
            raise ValueError("ArgumentBinding needs exactly one of 'literal' or 'parameter'.")
        if self.has_literal:
            try:
                normalize_json(self.literal)
            except EvidenceError as exc:
                raise ValueError("Literal bindings must contain only finite JSON values.") from exc
        return self
