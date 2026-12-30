"""Complete control definition saved as `<id>.yaml`."""

from typing import Annotated, Union

from pydantic import Field, field_validator, model_validator

from vatuta.policy.expressions import extract_argument_template_params
from vatuta.policy.json_schema import has_safe_interpolation_constraint
from vatuta.policy.models.control_source import ControlSource
from vatuta.policy.models.control_test_cases import ControlTestCases
from vatuta.policy.models.creation_check import CreationCheck
from vatuta.policy.models.deterministic_criterion import DeterministicCriterion
from vatuta.policy.models.evidence_declaration import EvidenceDeclaration
from vatuta.policy.models.parameter_declaration import ParameterDeclaration
from vatuta.policy.models.policy_model import PolicyModel
from vatuta.policy.models.semantic_criterion import SemanticCriterion

CONTROL_ID_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"

Criterion = Annotated[Union[DeterministicCriterion, SemanticCriterion], Field(discriminator="mode")]


class ControlDefinition(PolicyModel):
    """One atomic, self-testing rule."""

    id: str = Field(
        ...,
        pattern=CONTROL_ID_PATTERN,
        description='Deterministic kebab-case slug `f"{policy_id}-{rule_id}"` (or `rule_id` if already prefixed). '
        "Unique per call.",
    )
    description: str = Field(..., min_length=1, description="Human-readable rule obligation.")
    tags: list[str] = Field(
        default_factory=list,
        description="Deduplicated non-empty tags (combines LLM-inferred tags + caller request `tags`).",
    )
    source: ControlSource = Field(..., description="Provenance back to the policy text.")
    parameters: dict[str, ParameterDeclaration] = Field(
        default_factory=dict,
        description="Map of parameter name -> declaration (`{}` allowed when no inputs needed).",
    )
    evidence: list[EvidenceDeclaration] = Field(
        ..., min_length=1, description="Non-empty list of independent MCP tool calls with unique `name`s."
    )
    selection: str = Field(..., min_length=1, description="JSONata expression evaluated over `{evidence, parameters}`.")
    criterion: Criterion = Field(..., description='Discriminated by `mode` ("deterministic" or "llm").')
    test_cases: ControlTestCases = Field(
        ..., description="Mandatory embedded completeness, selection, and criterion tests."
    )
    creation_check: CreationCheck = Field(..., description="Creation-time live trial summary.")

    @field_validator("tags")
    @classmethod
    def _clean_tags(cls, tags: list[str]) -> list[str]:
        cleaned: list[str] = []
        for tag in tags:
            if not tag.strip():
                raise ValueError("tags must be non-empty.")
            if tag not in cleaned:
                cleaned.append(tag)
        return cleaned

    @model_validator(mode="after")
    def _validate_references(self) -> "ControlDefinition":
        names = [item.name for item in self.evidence]
        if len(set(names)) != len(names):
            raise ValueError("Evidence names must be unique inside a control.")
        self._validate_completeness_coverage(names)
        for item in self.evidence:
            for argument, binding in item.arguments.items():
                if binding.parameter is not None and binding.parameter not in self.parameters:
                    raise ValueError(f"Evidence '{item.name}' argument '{argument}' binds undeclared parameter.")
                if binding.template is not None:
                    for name in extract_argument_template_params(binding.template):
                        if name not in self.parameters:
                            raise ValueError(
                                f"Evidence '{item.name}' argument '{argument}' template uses undeclared parameter "
                                f"'{name}'."
                            )
                        if not has_safe_interpolation_constraint(self.parameters[name].value_schema):
                            raise ValueError(
                                f"Parameter '{name}' interpolated into evidence '{item.name}' argument '{argument}' "
                                "requires a restrictive non-wildcard RE2 pattern, enum, or const."
                            )
        return self

    def _validate_completeness_coverage(self, names: list[str]) -> None:
        coverage: dict[str, set[bool]] = {name: set() for name in names}
        for case in self.test_cases.completeness_tests:
            if case.evidence not in coverage:
                raise ValueError("Completeness tests must refer to declared evidence.")
            coverage[case.evidence].add(case.expected_complete)
        if any(states != {True, False} for states in coverage.values()):
            raise ValueError("Each declaration needs complete and incomplete test cases.")
