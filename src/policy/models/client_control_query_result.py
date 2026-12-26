"""Result of a local control search."""

from typing import Any, ClassVar, Optional

from pydantic import Field

from src.policy.models.error_detail import ErrorDetail
from src.policy.models.merged_parameter import MergedParameter
from src.policy.models.policy_model import PolicyModel


class ClientControlQueryResult(PolicyModel):
    """Projected controls, optional merged parameters, and errors."""

    omit_when_none: ClassVar[tuple[str, ...]] = ("merged_parameters",)

    controls: list[dict[str, Any]] = Field(default_factory=list, description="Projected or full controls with `file`.")
    merged_parameters: Optional[list[MergedParameter]] = Field(
        default=None, description="Omitted when `include_merged_parameters` is false."
    )
    errors: list[ErrorDetail] = Field(default_factory=list, description="Query errors.")
