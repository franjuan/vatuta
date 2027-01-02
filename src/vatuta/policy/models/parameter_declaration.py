"""Parameter declaration for a control."""

from typing import Any, ClassVar, Optional

from pydantic import Field, model_validator

from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.evidence_response import normalize_json
from vatuta.policy.json_schema import check_schema, validation_error
from vatuta.policy.models.policy_model import PolicyModel


class ParameterDeclaration(PolicyModel):
    """Named control input with a JSON Schema, optional trial value, and optional execution default."""

    omit_when_unset: ClassVar[tuple[str, ...]] = ("construction_value", "default")

    description: str = Field(..., min_length=1, description="Parameter meaning for users and agents.")
    required: bool = Field(
        default=True,
        description="Defaults to `true`. Set to `false` to allow omission when there is no default.",
    )
    value_schema: dict[str, Any] = Field(..., description="Self-contained JSON Schema 2020-12 (no network `$ref`).")
    construction_value: Optional[Any] = Field(
        default=None,
        description="Trial value for creation only (optional when `trial_attempts == 0`). Never used as execution default.",
    )
    default: Optional[Any] = Field(
        default=None,
        description="Explicit execution default (presence tracked separately from `null`).",
    )

    @property
    def has_default(self) -> bool:
        """Whether a default was declared (an explicit `null` counts as declared)."""
        return "default" in self.model_fields_set

    @property
    def has_construction_value(self) -> bool:
        """Whether a construction value was declared."""
        return "construction_value" in self.model_fields_set

    @model_validator(mode="after")
    def _validate_values(self) -> "ParameterDeclaration":
        try:
            normalize_json(self.value_schema)
            if self.has_default:
                normalize_json(self.default)
            if self.has_construction_value:
                normalize_json(self.construction_value)
        except EvidenceError as exc:
            raise ValueError("Parameter schemas and values must contain only finite JSON values.") from exc
        check_schema(self.value_schema)
        for label, present, value in (
            ("default", self.has_default, self.default),
            ("construction_value", self.has_construction_value, self.construction_value),
        ):
            error = validation_error(self.value_schema, value) if present else None
            if error:
                raise ValueError(f"{label} does not match value_schema: {error}")
        return self
