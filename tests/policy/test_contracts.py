"""Contract tests for policy models and the reference control."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from vatuta.policy.files import query_controls, save_controls
from vatuta.policy.models.argument_binding import ArgumentBinding
from vatuta.policy.models.client_control_query import ClientControlQuery
from vatuta.policy.models.client_control_query_result import ClientControlQueryResult
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.merged_parameter import MergedParameter
from vatuta.policy.models.parameter_declaration import ParameterDeclaration
from vatuta.policy.models.policy_create_request import PolicyCreateRequest
from vatuta.policy.models.policy_execute_request import PolicyExecuteRequest
from vatuta.policy.models.policy_execute_result import PolicyExecuteResult
from vatuta.policy.models.semantic_criterion import SemanticCriterion
from vatuta.policy.models.subject_result import SubjectResult


@pytest.mark.parametrize("value", [float("nan"), {1: "value"}, object()])
def test_argument_binding_rejects_non_json_literals(value: Any) -> None:
    """Inline literal bindings must be valid JSON even outside YAML loading."""
    with pytest.raises(ValidationError):
        ArgumentBinding(literal=value)


def test_argument_binding_accepts_explicit_null_literal() -> None:
    """An explicit null literal is different from an absent binding."""
    assert ArgumentBinding(literal=None).model_dump() == {"literal": None}


def test_argument_binding_template_validation_and_exclusivity() -> None:
    """Template bindings allow safe placeholders and enforce mutual exclusivity."""
    binding = ArgumentBinding(template="repo:{owner}/{repo} is:open")
    assert binding.model_dump() == {"template": "repo:{owner}/{repo} is:open"}
    with pytest.raises(ValidationError):
        ArgumentBinding(literal="x", template="repo:{owner}")
    with pytest.raises(ValidationError):
        ArgumentBinding(parameter="owner", template="repo:{owner}")
    for bad in ("no placeholders", "{a.b}", "{a[0]}", "{a!r}", "{a:>5}", "{__init__}"):
        with pytest.raises(ValidationError):
            ArgumentBinding(template=bad)


def test_parameter_declaration_rejects_invalid_re2_pattern() -> None:
    """Invalid RE2 regex patterns in value_schema are rejected at declaration time."""
    with pytest.raises(ValidationError):
        ParameterDeclaration.model_validate(
            {"description": "bad regex", "value_schema": {"type": "string", "pattern": "(?<=foo)bar"}}
        )


def test_control_rejects_unconstrained_template_parameter(reference_control_dict: dict[str, Any]) -> None:
    """String parameters interpolated in argument templates require a restrictive pattern."""
    data = reference_control_dict
    data["parameters"]["repository"]["value_schema"] = {"type": "string"}
    data["evidence"][0]["arguments"]["repository"] = {"template": "repo:{repository}"}
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(data)
    data["parameters"]["repository"]["value_schema"] = {"type": "string", "pattern": ".*"}
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(data)
    data["parameters"]["repository"]["value_schema"] = {
        "type": "string",
        "pattern": "^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$",
    }
    assert ControlDefinition.model_validate(data).evidence[0].arguments["repository"].template == "repo:{repository}"


@pytest.mark.parametrize("field", ["value_schema", "default", "construction_value"])
def test_parameter_declaration_rejects_non_json_values(field: str) -> None:
    """Inline parameter declarations cannot contain non-JSON values."""
    payload: dict[str, Any] = {"description": "input", "value_schema": {}}
    payload[field] = {"value": float("nan")}
    with pytest.raises(ValidationError):
        ParameterDeclaration.model_validate(payload)


def test_semantic_criterion_requires_subject_paths() -> None:
    """Semantic criteria must explicitly declare the subject projection."""
    with pytest.raises(ValidationError):
        SemanticCriterion.model_validate(
            {"mode": "llm", "condition": "c", "deterministic_insufficiency": "x", "violation_message": "m"}
        )


def test_control_rejects_missing_required_field_and_unknown_mode(reference_control_dict: dict[str, Any]) -> None:
    """Required fields and criterion discriminator values are enforced at the contract boundary."""
    missing = dict(reference_control_dict)
    del missing["source"]
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(missing)
    invalid = dict(reference_control_dict)
    invalid["criterion"] = {"mode": "unknown"}
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(invalid)


def test_query_contract_serializes_projected_and_full_controls(
    reference_control_dict: dict[str, Any], tmp_path: Path
) -> None:
    """Both query projections preserve the contract and distinguish explicit null from absent defaults."""
    data = reference_control_dict
    names = list(data["parameters"])
    data["parameters"][names[0]]["value_schema"]["type"] = ["string", "null"]
    data["parameters"][names[0]]["default"] = None
    data["parameters"][names[1]].pop("default", None)
    control = ControlDefinition.model_validate(data)
    save_controls([control], tmp_path)
    for projection in (["id", "parameters"], ["full"]):
        result = query_controls(tmp_path, ClientControlQuery(projection=projection))
        serialized = result.model_dump(mode="json")
        assert ClientControlQueryResult.model_validate(serialized).controls[0]["file"] == f"{control.id}.yaml"
        parameters = serialized["controls"][0]["parameters"]
        assert parameters[names[0]]["default"] is None
        assert "default" not in parameters[names[1]]


def test_reference_control_round_trips(reference_control_dict: dict[str, Any]) -> None:
    """Reference control validates and dumps back to equivalent JSON."""
    control = ControlDefinition.model_validate(reference_control_dict)
    again = ControlDefinition.model_validate(yaml.safe_load(yaml.safe_dump(control.model_dump(mode="json"))))
    assert again == control
    assert control.creation_check.model_dump(mode="json") == {"trial": "skipped", "criterion_executed": False}


def test_unknown_field_rejected(reference_control_dict: dict[str, Any]) -> None:
    """Unknown fields fail validation."""
    reference_control_dict["surprise"] = 1
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(reference_control_dict)


@pytest.mark.parametrize("field", ["complete_when", "trace_safe_text_paths", "trace_redact_paths"])
def test_evidence_contract_rejects_invalid_fields(reference_control_dict: dict[str, Any], field: str) -> None:
    """Completeness is required and trace paths validate as RFC 6901 pointers."""
    item = reference_control_dict["evidence"][0]
    if field == "complete_when":
        item.pop(field)
    else:
        item[field] = ["not-a-pointer"]
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(reference_control_dict)


def test_completeness_cases_cover_each_declaration(reference_control_dict: dict[str, Any]) -> None:
    """Every declaration needs both complete and incomplete synthetic cases."""
    reference_control_dict["test_cases"]["completeness_tests"].pop()
    with pytest.raises(ValidationError, match="complete and incomplete"):
        ControlDefinition.model_validate(reference_control_dict)


def test_default_presence_tracked() -> None:
    """Explicit null default is kept; absent default is omitted."""
    schema = {"type": ["string", "null"]}
    explicit = ParameterDeclaration(description="d", value_schema=schema, default=None)
    absent = ParameterDeclaration(description="d", value_schema=schema)
    assert explicit.model_dump(mode="json")["default"] is None
    assert "default" not in absent.model_dump(mode="json")
    assert explicit.has_default and not absent.has_default


def test_default_must_match_schema() -> None:
    """A default that violates the schema is rejected."""
    with pytest.raises(ValidationError):
        ParameterDeclaration(description="d", value_schema={"type": "string"}, default=None)


def test_network_ref_rejected() -> None:
    """Network $ref is not allowed in value_schema."""
    with pytest.raises(ValidationError):
        ParameterDeclaration(description="d", value_schema={"$ref": "https://example.test/s.json"})


def test_local_schema_reference_resolves_without_network() -> None:
    """Self-contained references still validate parameter values."""
    declaration = ParameterDeclaration(
        description="d",
        value_schema={"$defs": {"number": {"type": "integer"}}, "$ref": "#/$defs/number"},
        default=2,
    )
    assert declaration.default == 2
    with pytest.raises(ValidationError):
        ParameterDeclaration(description="d", value_schema=declaration.value_schema, default="invalid")


@pytest.mark.parametrize("paths", [[], ["/a", "/a"], [""], ["a"], ["/a~2"]])
def test_semantic_subject_paths_rejected(paths: list[str]) -> None:
    """Empty, duplicate, root and malformed pointers are rejected."""
    with pytest.raises(ValidationError):
        SemanticCriterion(
            mode="llm", condition="c", deterministic_insufficiency="x", subject_paths=paths, violation_message="m"
        )


def test_semantic_subject_paths_accept_escapes_and_indices() -> None:
    """Escaped keys and explicit indices are accepted."""
    criterion = SemanticCriterion(
        mode="llm",
        condition="c",
        deterministic_insufficiency="x",
        subject_paths=["/a~1b", "/items/0/t~0"],
        violation_message="m",
    )
    assert len(criterion.subject_paths) == 2


def test_test_cases_need_coverage(reference_control_dict: dict[str, Any]) -> None:
    """Missing NON_COMPLIANT or NOT_APPLICABLE cases fail."""
    broken = json.loads(json.dumps(reference_control_dict))
    broken["test_cases"]["criterion_tests"].pop()
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(broken)
    broken = json.loads(json.dumps(reference_control_dict))
    broken["test_cases"]["selection_tests"].pop()
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(broken)


def test_duplicate_subject_ids_rejected_in_expected_subjects(reference_control_dict: dict[str, Any]) -> None:
    """Duplicate expected subject ids fail."""
    broken = json.loads(json.dumps(reference_control_dict))
    subjects = broken["test_cases"]["selection_tests"][0]["expected_subjects"]
    subjects[1]["id"] = subjects[0]["id"]
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(broken)


def test_undeclared_binding_rejected(reference_control_dict: dict[str, Any]) -> None:
    """Evidence cannot bind an undeclared parameter."""
    broken = json.loads(json.dumps(reference_control_dict))
    broken["evidence"][0]["arguments"]["repository"] = {"parameter": "nope"}
    with pytest.raises(ValidationError):
        ControlDefinition.model_validate(broken)


def test_subject_result_omits_message_when_absent() -> None:
    """violation_message is omitted unless set."""
    assert "violation_message" not in SubjectResult(id="1", descriptive_id="d", state="COMPLIANT").model_dump(
        mode="json"
    )


@pytest.mark.parametrize("state", ["COMPLIANT", "ERROR"])
def test_only_non_compliant_subject_has_violation_message(state: str) -> None:
    """A violation message is invalid for compliant and error subjects."""
    with pytest.raises(ValidationError):
        SubjectResult.model_validate({"id": "1", "descriptive_id": "PR", "state": state, "violation_message": "Fix"})


def test_subject_result_requires_nonblank_ids_and_violation_for_non_compliance() -> None:
    """Subject identity and violation state cannot produce incomplete findings."""
    with pytest.raises(ValidationError):
        SubjectResult(id=" ", descriptive_id="PR", state="COMPLIANT")
    with pytest.raises(ValidationError):
        SubjectResult(id="1", descriptive_id="PR", state="NON_COMPLIANT")


def test_merged_parameter_serialization_by_presence() -> None:
    """Merged default is written only when present."""
    absent = MergedParameter(name="p", value_schema={}, required=False, controls=[])
    explicit = MergedParameter(name="p", value_schema={}, required=False, controls=[], default=None)
    assert "default" not in absent.model_dump(mode="json")
    assert explicit.model_dump(mode="json")["default"] is None


def test_creation_result_never_mixes_controls_and_errors(reference_control: ControlDefinition) -> None:
    """Creation failures cannot release partially constructed controls."""
    from vatuta.policy.models.error_detail import ErrorDetail
    from vatuta.policy.models.policy_create_result import PolicyCreateResult

    error = ErrorDetail(code="TEST_FAILURE", stage="creation", message="Failure")
    with pytest.raises(ValidationError):
        PolicyCreateResult(invocation_id="id", controls=[reference_control], errors=[error])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), {1: "bad"}, object()])
def test_execution_request_rejects_non_json_values(reference_control: ControlDefinition, value: Any) -> None:
    """Execution inputs must be strictly JSON before any evidence or model call."""
    with pytest.raises(ValidationError):
        PolicyExecuteRequest(controls=[reference_control], parameters={"test": value})


def test_requests_and_schemas() -> None:
    """Create/execute request rules and MCP-ready JSON schemas."""
    with pytest.raises(ValidationError):
        PolicyCreateRequest(policy_text="  ")
    with pytest.raises(ValidationError):
        PolicyCreateRequest(policy_text="x", trial_attempts=-1)
    assert PolicyExecuteRequest(controls=[]).result_filter == "violations"
    schema = PolicyExecuteResult.model_json_schema()
    assert schema["properties"]["invocation_id"]["description"]
