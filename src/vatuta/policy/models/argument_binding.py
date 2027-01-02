"""Whole-value binding for an evidence argument."""

from typing import Any, ClassVar, Optional

from pydantic import Field, model_validator

from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.evidence_response import normalize_json
from vatuta.policy.expression_error import ExpressionError
from vatuta.policy.expressions import extract_argument_template_params
from vatuta.policy.models.policy_model import PolicyModel


class ArgumentBinding(PolicyModel):
    """Exactly one of `{literal: <JSON>}`, `{parameter: <name>}`, or `{template: <str>}`."""

    omit_when_unset: ClassVar[tuple[str, ...]] = ("literal",)
    omit_when_none: ClassVar[tuple[str, ...]] = ("parameter", "template")

    literal: Optional[Any] = Field(default=None, description="Literal JSON value (an explicit null is allowed).")
    parameter: Optional[str] = Field(default=None, min_length=1, description="Declared parameter name to bind.")
    template: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Safe format string with bare `{param_name}` placeholders (scalar parameters only).",
    )

    @property
    def has_literal(self) -> bool:
        """Whether a literal value was supplied."""
        return "literal" in self.model_fields_set

    @model_validator(mode="after")
    def _exactly_one(self) -> "ArgumentBinding":
        modes = sum((self.has_literal, self.parameter is not None, self.template is not None))
        if modes != 1:
            raise ValueError("ArgumentBinding needs exactly one of 'literal', 'parameter', or 'template'.")
        if self.has_literal:
            try:
                normalize_json(self.literal)
            except EvidenceError as exc:
                raise ValueError("Literal bindings must contain only finite JSON values.") from exc
        if self.template is not None:
            try:
                extract_argument_template_params(self.template)
            except ExpressionError as exc:
                raise ValueError(str(exc)) from exc
        return self
