"""Per-control execution result."""

from typing import Any, ClassVar, Literal, Optional

from pydantic import Field

from vatuta.policy.models.control_source import ControlSource
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.models.subject_result import SubjectResult


class ControlResult(PolicyModel):
    """Self-contained result of one control."""

    omit_when_none: ClassVar[tuple[str, ...]] = ("outcome",)

    control_id: str = Field(..., description="`id` of the executed ControlDefinition.")
    source: ControlSource = Field(..., description="Policy provenance (always included).")
    parameters: dict[str, Any] = Field(..., description="Effective resolved parameters of this control only.")
    evaluation_mode: Literal["deterministic", "llm"] = Field(..., description="Declared criterion mode.")
    subjects: list[SubjectResult] = Field(default_factory=list, description="Subjects filtered by `result_filter`.")
    errors: list[ErrorDetail] = Field(default_factory=list, description="All control and subject errors.")
    outcome: Optional[Literal["ERROR", "NOT_APPLICABLE"]] = Field(
        default=None, description="Omitted on error-free non-empty runs."
    )
