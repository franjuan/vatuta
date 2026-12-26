"""JSON Schema 2020-12 helpers for parameter declarations and tool arguments."""

import json
from typing import Any, Optional

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from referencing.exceptions import Unresolvable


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


def check_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Validate that a schema is valid JSON Schema 2020-12 without network references.

    Args:
        schema (dict[str, Any]): Candidate schema.

    Returns:
        dict[str, Any]: The unchanged schema.

    Raises:
        ValueError: If the schema is invalid or contains a non-local `$ref`.
    """
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid JSON Schema: {exc.message}") from exc
    remote = _find_remote_refs(schema)
    if remote:
        raise ValueError(f"Network or external $ref is not allowed: {remote[0]}")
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
