"""Shared error record."""

from typing import ClassVar, Optional

from pydantic import Field

from vatuta.policy.models.policy_model import PolicyModel


class ErrorDetail(PolicyModel):
    """Structured error with stage, optional control/subject/parameter context."""

    omit_when_none: ClassVar[tuple[str, ...]] = (
        "control_id",
        "parameter",
        "subject_id",
        "descriptive_id",
        "selection_index",
        "unsaved_paths",
    )

    code: str = Field(..., description="Stable error code.")
    stage: str = Field(..., description="Pipeline stage that raised the error.")
    message: str = Field(..., description="Human-readable message (credentials redacted).")
    control_id: Optional[str] = Field(default=None, description="Affected control.")
    parameter: Optional[str] = Field(default=None, description="Affected parameter name.")
    subject_id: Optional[str] = Field(default=None, description="Affected subject id.")
    descriptive_id: Optional[str] = Field(default=None, description="Affected subject descriptive id.")
    selection_index: Optional[int] = Field(default=None, description="Index in the selection output.")
    unsaved_paths: Optional[list[str]] = Field(
        default=None, description="Client write failures: paths not saved, relative to the output directory."
    )
