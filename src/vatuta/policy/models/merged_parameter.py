"""Deduplicated parameter requirement across selected controls."""

from typing import Any, ClassVar, Optional

from pydantic import Field

from vatuta.policy.models.merged_parameter_control import MergedParameterControl
from vatuta.policy.models.policy_model import PolicyModel


class MergedParameter(PolicyModel):
    """One entry per parameter name across a selection."""

    omit_when_unset: ClassVar[tuple[str, ...]] = ("default",)

    name: str = Field(..., description="Parameter name.")
    value_schema: dict[str, Any] = Field(..., description="Normalized JSON Schema shared by all declarations.")
    required: bool = Field(..., description="True exactly when an explicit request value is required.")
    default: Optional[Any] = Field(default=None, description="Eligible declared default (explicit null is kept).")
    controls: list[MergedParameterControl] = Field(..., description="Controls referencing this parameter.")

    @property
    def has_default(self) -> bool:
        """Whether an eligible default exists."""
        return "default" in self.model_fields_set
