"""Shared parameter merging and resolution used by query, guided check, and execution."""

from typing import Any

from vatuta.policy.json_schema import canonical_json, validation_error
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.merged_parameter import MergedParameter
from vatuta.policy.models.merged_parameter_control import MergedParameterControl
from vatuta.policy.models.parameter_declaration import ParameterDeclaration

STAGE = "parameters"


def _declarations(controls: list[ControlDefinition]) -> dict[str, list[tuple[ControlDefinition, ParameterDeclaration]]]:
    grouped: dict[str, list[tuple[ControlDefinition, ParameterDeclaration]]] = {}
    for control in controls:
        for name, declaration in control.parameters.items():
            grouped.setdefault(name, []).append((control, declaration))
    return grouped


def _conflict(name: str, message: str, control_id: str) -> ErrorDetail:
    return ErrorDetail(code="PARAMETER_CONFLICT", stage=STAGE, message=message, parameter=name, control_id=control_id)


def _merge_one(
    name: str, entries: list[tuple[ControlDefinition, ParameterDeclaration]]
) -> tuple[MergedParameter | None, list[ErrorDetail]]:
    first_control, first = entries[0]
    errors: list[ErrorDetail] = []
    for control, declaration in entries[1:]:
        if canonical_json(declaration.value_schema) != canonical_json(first.value_schema):
            msg = (
                f"Parameter '{name}' has incompatible value_schema in controls '{first_control.id}' and '{control.id}'."
            )
            errors.append(_conflict(name, msg, control.id))
    defaults = [(c, d) for c, d in entries if d.has_default]
    for control, declaration in defaults[1:]:
        if canonical_json(declaration.default) != canonical_json(defaults[0][1].default):
            msg = f"Parameter '{name}' declares different defaults in '{defaults[0][0].id}' and '{control.id}'."
            errors.append(_conflict(name, msg, control.id))
    if errors:
        return None, errors
    required = any(d.required and not d.has_default for _, d in entries)
    refs = [MergedParameterControl(control_id=c.id, description=c.description) for c, _ in entries]
    fields: dict[str, Any] = {"name": name, "value_schema": first.value_schema, "required": required, "controls": refs}
    if defaults and not required:
        fields["default"] = defaults[0][1].default
    return MergedParameter(**fields), []


def merge_parameters(controls: list[ControlDefinition]) -> tuple[list[MergedParameter], list[ErrorDetail]]:
    """Merge same-name parameters across controls into one entry per name.

    Args:
        controls (list[ControlDefinition]): Selected controls.

    Returns:
        tuple[list[MergedParameter], list[ErrorDetail]]: Merged entries sorted by name and `PARAMETER_CONFLICT`
            errors (entries are empty when any conflict exists).
    """
    merged: list[MergedParameter] = []
    errors: list[ErrorDetail] = []
    for name, entries in sorted(_declarations(controls).items()):
        entry, entry_errors = _merge_one(name, entries)
        errors.extend(entry_errors)
        if entry is not None:
            merged.append(entry)
    return ([], errors) if errors else (merged, [])


def _check_value(merged: MergedParameter, value: Any) -> list[ErrorDetail]:
    problem = validation_error(merged.value_schema, value)
    if problem is None:
        return []
    return [
        ErrorDetail(
            code="INVALID_PARAMETER_VALUE",
            stage=STAGE,
            message=f"Parameter '{merged.name}' is invalid: {problem}",
            parameter=merged.name,
            control_id=ref.control_id,
        )
        for ref in merged.controls
    ]


def _missing(merged: MergedParameter) -> list[ErrorDetail]:
    return [
        ErrorDetail(
            code="MISSING_PARAMETER",
            stage=STAGE,
            message=f"Required parameter '{merged.name}' needs an explicit value.",
            parameter=merged.name,
            control_id=ref.control_id,
        )
        for ref in merged.controls
    ]


def resolve_parameters(
    controls: list[ControlDefinition], request_parameters: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], list[ErrorDetail]]:
    """Resolve invocation values: explicit request value, then eligible declared default (never construction values).

    Extra request keys are ignored; each control receives only its own declared parameters.

    Args:
        controls (list[ControlDefinition]): Controls with unique IDs.
        request_parameters (dict[str, Any]): Explicit invocation values.

    Returns:
        tuple[dict[str, dict[str, Any]], list[ErrorDetail]]: Resolved values per control ID and all
            `PARAMETER_CONFLICT`, `MISSING_PARAMETER`, and `INVALID_PARAMETER_VALUE` errors.
    """
    merged, errors = merge_parameters(controls)
    if errors:
        return {}, errors
    values: dict[str, Any] = {}
    for entry in merged:
        if entry.name in request_parameters:
            errors.extend(_check_value(entry, request_parameters[entry.name]))
            values[entry.name] = request_parameters[entry.name]
        elif entry.required:
            errors.extend(_missing(entry))
        elif entry.has_default:
            values[entry.name] = entry.default
    resolved = {c.id: {n: values[n] for n in c.parameters if n in values} for c in controls}
    return ({}, errors) if errors else (resolved, [])
