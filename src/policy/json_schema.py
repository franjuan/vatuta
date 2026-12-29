"""JSON Schema 2020-12 helpers for parameter declarations and tool arguments."""

import json
import re
from typing import Any, Optional

import re2
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from referencing.exceptions import Unresolvable

_SAFE_SCALAR_TYPES = frozenset({"integer", "number", "boolean"})
_WILDCARD_BODY = re.compile(r"^\^?(?:\.\*|\.\+)\$?$")


def _find_remote_refs(node: Any) -> list[str]:
    refs: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"$ref", "$dynamicRef"} and isinstance(value, str) and not value.startswith("#"):
                refs.append(value)
            refs.extend(_find_remote_refs(value))
    elif isinstance(node, list):
        for item in node:
            refs.extend(_find_remote_refs(item))
    return refs


def _validate_patterns(node: Any) -> None:
    if isinstance(node, dict):
        pattern = node.get("pattern")
        if isinstance(pattern, str):
            try:
                re2.compile(pattern)
            except re2.error as exc:
                raise ValueError(f"Invalid RE2 regex pattern '{pattern}': {exc}") from exc
        for value in node.values():
            _validate_patterns(value)
    elif isinstance(node, list):
        for item in node:
            _validate_patterns(item)


def has_safe_interpolation_constraint(schema: dict[str, Any]) -> bool:
    """Return True when a parameter schema is safe to interpolate into an argument template.

    Non-string scalars (`integer`, `number`, `boolean`) and schemas constrained by `enum` or
    `const` (without `null`) are allowed. String schemas require an explicit, non-wildcard
    RE2-valid `pattern`.

    Args:
        schema (dict[str, Any]): Parameter JSON Schema.

    Returns:
        bool: Whether the parameter can be safely interpolated into a string template.
    """
    if "const" in schema:
        return isinstance(schema["const"], (str, int, float, bool))
    if "enum" in schema:
        values = schema["enum"]
        return isinstance(values, list) and bool(values) and all(isinstance(v, (str, int, float, bool)) for v in values)
    declared_type = schema.get("type")
    if isinstance(declared_type, list):
        return False
    if declared_type in _SAFE_SCALAR_TYPES:
        return True
    if declared_type != "string":
        return False
    pattern = schema.get("pattern")
    if not isinstance(pattern, str) or not pattern.strip():
        return False
    return not _WILDCARD_BODY.match(pattern.strip())


def check_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Validate that a schema is valid JSON Schema 2020-12 without network references.

    Args:
        schema (dict[str, Any]): Candidate schema.

    Returns:
        dict[str, Any]: The unchanged schema.

    Raises:
        ValueError: If the schema is invalid, has an invalid RE2 pattern, or uses a non-local `$ref`.
    """
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid JSON Schema: {exc.message}") from exc
    remote = _find_remote_refs(schema)
    if remote:
        raise ValueError(f"Network or external $ref is not allowed: {remote[0]}")
    _validate_patterns(schema)
    return schema


def validation_error(schema: dict[str, Any], value: Any) -> Optional[str]:
    """Validate a value against a schema without type coercion.

    Args:
        schema (dict[str, Any]): Valid JSON Schema.
        value (Any): JSON value to check.

    Returns:
        Optional[str]: A short error message, or None when the value conforms.
    """
    validator = Draft202012Validator(schema, registry=Registry())
    try:
        error = next(iter(validator.iter_errors(value)), None)
    except Unresolvable:
        return "JSON Schema reference could not be resolved."
    if error is None:
        return None
    location = "/".join(str(part) for part in error.absolute_path)
    return f"{error.message}" + (f" (at '{location}')" if location else "")


def canonical_json(value: Any) -> str:
    """Return a deterministic JSON string used to compare normalized schemas and defaults.

    Args:
        value (Any): JSON-compatible value.

    Returns:
        str: Canonical JSON with sorted keys.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
