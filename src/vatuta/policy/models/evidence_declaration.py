"""Independent read-only MCP tool call declared by a control."""

from typing import ClassVar

from pydantic import Field, field_validator

from vatuta.policy.models.evidence_draft import EvidenceDraft
from vatuta.policy.pointers import validate_pointer


class EvidenceDeclaration(EvidenceDraft):
    """MCP call with a query-specific completeness rule and optional trace paths."""

    omit_when_unset: ClassVar[tuple[str, ...]] = ("trace_redact_paths", "trace_safe_text_paths")

    complete_when: str = Field(..., min_length=1, description="JSONata boolean over {data, arguments, response}.")
    trace_redact_paths: list[str] = Field(default_factory=list, description="JSON Pointers to redact in traces.")
    trace_safe_text_paths: list[str] = Field(
        default_factory=list, description="When nonempty, JSON Pointers to text allowed in traces."
    )

    @field_validator("trace_redact_paths", "trace_safe_text_paths")
    @classmethod
    def _valid_pointers(cls, paths: list[str]) -> list[str]:
        for path in paths:
            validate_pointer(path, allow_root=True)
        return paths
