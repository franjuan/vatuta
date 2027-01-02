"""Request for `PolicyService.execute`."""

from typing import Any, Literal

from pydantic import Field, field_validator

from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.evidence_response import normalize_json
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.policy_model import PolicyModel


class PolicyExecuteRequest(PolicyModel):
    """Inline controls with explicit parameters (emptiness and duplicate IDs are checked in Stage E0)."""

    controls: list[ControlDefinition] = Field(..., description="Inline controls with unique `id`s.")
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Map of parameter name -> explicit JSON invocation value."
    )
    result_filter: Literal["violations", "all"] = Field(
        default="violations", description='"violations" or "all"; errors are always retained.'
    )

    @field_validator("parameters")
    @classmethod
    def _json_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            normalize_json(value)
        except EvidenceError as exc:
            raise ValueError("Parameters must contain only finite JSON values.") from exc
        return value
