"""RFC 6901 JSON Pointer helpers shared by criteria and evidence traces."""

import re
from typing import Any

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")


def validate_pointer(pointer: str, allow_root: bool = False) -> str:
    """Validate the syntax of an RFC 6901 JSON Pointer.

    Args:
        pointer (str): Candidate pointer.
        allow_root (bool): Accept the empty (root) pointer when True.

    Returns:
        str: The unchanged pointer.

    Raises:
        ValueError: If the pointer is malformed or is the root pointer when not allowed.
    """
    if pointer == "":
        if allow_root:
            return pointer
        raise ValueError("Root JSON Pointer is not allowed.")
    if not pointer.startswith("/"):
        raise ValueError(f"Malformed JSON Pointer '{pointer}': must start with '/'.")
    if _BAD_ESCAPE.search(pointer):
        raise ValueError(f"Malformed JSON Pointer '{pointer}': '~' must be followed by '0' or '1'.")
    return pointer


def split_pointer(pointer: str) -> list[str]:
    """Split a pointer into unescaped reference tokens.

    Args:
        pointer (str): Valid JSON Pointer.

    Returns:
        list[str]: Unescaped tokens (the `*` token is a literal key).
    """
    if pointer == "":
        return []
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer.split("/")[1:]]


def _step(current: Any, token: str) -> tuple[bool, Any]:
    if isinstance(current, dict):
        return (token in current, current.get(token))
    if isinstance(current, list) and _ARRAY_INDEX.match(token) and int(token) < len(current):
        return True, current[int(token)]
    return False, None


def resolve_pointer(data: Any, pointer: str) -> tuple[bool, Any]:
    """Resolve a pointer against JSON data, distinguishing absent from explicit null.

    Args:
        data (Any): JSON-compatible value.
        pointer (str): Valid JSON Pointer.

    Returns:
        tuple[bool, Any]: `(found, value)`; `found` is False when the target does not exist.
    """
    current = data
    for token in split_pointer(pointer):
        found, current = _step(current, token)
        if not found:
            return False, None
    return True, current
