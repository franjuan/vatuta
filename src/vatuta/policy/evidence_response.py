"""Parsing and strict JSON validation of MCP tool responses."""

import json
import math
from typing import Any

from vatuta.policy.evidence_error import EvidenceError

INVALID = "EVIDENCE_INVALID_RESPONSE"


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name}")


def normalize_json(value: Any) -> Any:
    """Return a deep copy of a strictly JSON-compatible value.

    Args:
        value (Any): Candidate payload.

    Returns:
        Any: Deep copy containing only JSON-compatible values.

    Raises:
        EvidenceError: `EVIDENCE_INVALID_RESPONSE` for non-string keys, non-finite numbers, or arbitrary objects.
    """
    try:
        return _normalize(value, set())
    except RecursionError:
        raise EvidenceError(INVALID, "Evidence response nesting is too deep.") from None


def _normalize(value: Any, ancestors: set[int]) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvidenceError(INVALID, "Evidence response contains a non-finite number.")
        return value
    if isinstance(value, (list, dict)):
        if id(value) in ancestors:
            raise EvidenceError(INVALID, "Evidence response contains a cyclic value.")
        ancestors.add(id(value))
        try:
            if isinstance(value, list):
                return [_normalize(item, ancestors) for item in value]
            if not all(isinstance(key, str) for key in value):
                raise EvidenceError(INVALID, "Evidence response contains a non-string object key.")
            return {key: _normalize(item, ancestors) for key, item in value.items()}
        finally:
            ancestors.remove(id(value))
    raise EvidenceError(INVALID, f"Evidence response contains an unsupported value of type {type(value).__name__}.")


def _parse_text_block(content: Any) -> Any:
    blocks = list(content or [])
    if len(blocks) != 1 or getattr(blocks[0], "type", None) != "text":
        raise EvidenceError(INVALID, "Evidence response must be structured JSON or a single JSON text block.")
    try:
        return json.loads(str(blocks[0].text), parse_constant=_reject_constant)
    except ValueError:
        raise EvidenceError(INVALID, "Evidence response text block is not valid JSON.") from None


def _unwrap_structured(structured: Any) -> Any:
    # FastMCP wraps string-returning tools as {"result": "<json>"}; unwrap inner JSON objects/arrays.
    if isinstance(structured, dict) and set(structured) == {"result"} and isinstance(structured["result"], str):
        try:
            parsed = json.loads(structured["result"], parse_constant=_reject_constant)
        except ValueError:
            return structured
        if isinstance(parsed, (dict, list)):
            return parsed
    return structured


def extract_payload(result: Any) -> Any:
    """Extract the validated payload: `structuredContent` first, else one JSON text block.

    Args:
        result (Any): SDK `CallToolResult`-shaped object.

    Returns:
        Any: Normalized JSON payload.

    Raises:
        EvidenceError: `EVIDENCE_INVALID_RESPONSE` for prose, malformed JSON, or invalid JSON values.
    """
    structured = getattr(result, "structuredContent", None)
    try:
        raw = (
            _unwrap_structured(structured)
            if structured is not None
            else _parse_text_block(getattr(result, "content", None))
        )
        return normalize_json(raw)
    except RecursionError:
        raise EvidenceError(INVALID, "Evidence response is nested too deeply.") from None


def serialize_response(result: Any) -> Any:
    """Serialize the SDK result for `complete_when` expressions.

    Args:
        result (Any): SDK `CallToolResult`-shaped object.

    Returns:
        Any: JSON-compatible representation (empty object when it cannot be serialized).
    """
    dump = getattr(result, "model_dump", None)
    if dump is None:
        return {}
    return dump(mode="json", by_alias=True, exclude_none=True)
