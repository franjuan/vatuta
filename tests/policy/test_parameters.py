"""Shared parameter merge and resolution tests."""

import json
from typing import Any

from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.parameters import merge_parameters, resolve_parameters

_UNSET: Any = object()


def _variant(base: dict[str, Any], cid: str, **params: dict[str, Any]) -> ControlDefinition:
    data = json.loads(json.dumps(base))
    data["id"] = cid
    data["parameters"] = {
        name: {"description": name, "value_schema": {"type": "string"}, **spec} for name, spec in params.items()
    }
    for item in data["evidence"]:
        item["arguments"] = {k: v for k, v in item["arguments"].items() if v.get("parameter") in params}
    return ControlDefinition.model_validate(data)


def _codes(errors: list[Any]) -> list[str]:
    return sorted(e.code for e in errors)


def test_mixed_defaults_require_explicit_value(reference_control_dict: dict[str, Any]) -> None:
    """A required parameter without default forces an explicit value for the whole selection."""
    a = _variant(reference_control_dict, "a", repository={"default": "app"})
    b = _variant(reference_control_dict, "b", repository={})
    merged, errors = merge_parameters([a, b])
    assert not errors
    dumped = merged[0].model_dump(mode="json")
    assert dumped["required"] is True and "default" not in dumped
    assert [c["control_id"] for c in dumped["controls"]] == ["a", "b"]
    resolved, errors = resolve_parameters([a, b], {})
    assert not resolved and _codes(errors) == ["MISSING_PARAMETER", "MISSING_PARAMETER"]
    assert {e.control_id for e in errors} == {"a", "b"}


def test_optional_second_uses_default(reference_control_dict: dict[str, Any]) -> None:
    """With required:false on the default-less declaration, the default fills in."""
    a = _variant(reference_control_dict, "a", repository={"default": "app"})
    b = _variant(reference_control_dict, "b", repository={"required": False})
    merged, _ = merge_parameters([a, b])
    assert merged[0].required is False and merged[0].default == "app"
    resolved, errors = resolve_parameters([a, b], {})
    assert not errors and resolved == {"a": {"repository": "app"}, "b": {"repository": "app"}}


def test_explicit_value_overrides_and_extra_keys_ignored(reference_control_dict: dict[str, Any]) -> None:
    """Explicit values win; extra keys are ignored; controls get only their own parameters."""
    a = _variant(reference_control_dict, "a", repository={"default": "app"})
    b = _variant(reference_control_dict, "b", project={"required": False})
    resolved, errors = resolve_parameters([a, b], {"repository": "x", "unused": 1})
    assert not errors
    assert resolved == {"a": {"repository": "x"}, "b": {}}


def test_conflicts_even_with_explicit_value(reference_control_dict: dict[str, Any]) -> None:
    """Incompatible schemas or defaults conflict regardless of explicit values."""
    a = _variant(reference_control_dict, "a", repository={"default": "x"})
    b = _variant(reference_control_dict, "b", repository={"default": "y"})
    assert _codes(resolve_parameters([a, b], {"repository": "z"})[1]) == ["PARAMETER_CONFLICT"]
    c = _variant(reference_control_dict, "c", repository={"value_schema": {"type": "integer"}})
    assert "PARAMETER_CONFLICT" in _codes(merge_parameters([a, c])[1])


def test_null_default_present_and_invalid_value(reference_control_dict: dict[str, Any]) -> None:
    """A declared null default is a present value; schema violations are reported."""
    a = _variant(
        reference_control_dict, "a", repository={"value_schema": {"type": ["string", "null"]}, "default": None}
    )
    merged, _ = merge_parameters([a])
    assert merged[0].has_default and merged[0].model_dump(mode="json")["default"] is None
    assert resolve_parameters([a], {})[0] == {"a": {"repository": None}}
    b = _variant(reference_control_dict, "b", repository={})
    assert _codes(resolve_parameters([b], {"repository": 5})[1]) == ["INVALID_PARAMETER_VALUE"]


def test_missing_values_identify_every_affected_control(reference_control_dict: dict[str, Any]) -> None:
    """Each missing shared value reports all controls that declare it."""
    controls = [
        _variant(reference_control_dict, "a", repository={}, project={}),
        _variant(reference_control_dict, "b", repository={}, project={}),
    ]
    values, errors = resolve_parameters(controls, {})
    assert values == {}
    assert {(error.parameter, error.control_id) for error in errors} == {
        ("repository", "a"),
        ("repository", "b"),
        ("project", "a"),
        ("project", "b"),
    }


def test_incompatible_parameter_schemas_reject_explicit_override(reference_control_dict: dict[str, Any]) -> None:
    """An explicit value cannot override an incompatibility between declarations."""
    first = _variant(reference_control_dict, "a", repository={})
    second = _variant(reference_control_dict, "b", repository={"value_schema": {"type": "integer"}})
    values, errors = resolve_parameters([first, second], {"repository": "app"})
    assert values == {}
    assert "PARAMETER_CONFLICT" in _codes(errors)


def test_optional_absence_and_explicit_null_are_distinct(reference_control_dict: dict[str, Any]) -> None:
    """An omitted optional value stays absent and an explicit null stays present."""
    control = _variant(
        reference_control_dict,
        "a",
        repository={"required": False, "value_schema": {"type": ["string", "null"]}},
        project={},
    )
    omitted, errors = resolve_parameters([control], {"project": "EXAMPLE"})
    assert not errors
    assert "repository" not in omitted["a"]
    explicit, errors = resolve_parameters([control], {"project": "EXAMPLE", "repository": None})
    assert not errors
    assert "repository" in explicit["a"] and explicit["a"]["repository"] is None


def test_construction_value_never_default(reference_control: ControlDefinition) -> None:
    """construction_value is ignored at execution."""
    resolved, errors = resolve_parameters([reference_control], {})
    assert not resolved
    assert {e.parameter for e in errors} == {"repository", "project"}
    assert all(e.control_id == reference_control.id and e.code == "MISSING_PARAMETER" for e in errors)
    merged, _ = merge_parameters([reference_control])
    assert all(not m.has_default for m in merged)
