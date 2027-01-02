"""Sanitized invocation traces: redaction, persistence, URI resolution, and reading."""

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Literal, Optional

from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.models.evidence_declaration import EvidenceDeclaration
from vatuta.policy.models.invocation_trace import InvocationTrace
from vatuta.policy.pointers import resolve_pointer, split_pointer
from vatuta.policy.trace_resource_error import TraceResourceError

REDACTED = "[REDACTED]"
TEXT_REDACTED = "[TEXT_REDACTED]"
_URI = re.compile(r"^vatuta://traces/policy/(construction|execution)/([A-Za-z0-9_.-]+)$")
_SENSITIVE_KEY = re.compile(
    r"(password|passwd|secret|token(?!s(?:_details)?$)|api[_-]?key|authorization|credential|private[_-]?key|cookie)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(?i)(bearer\s+[A-Za-z0-9._~+/=-]{8,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|sk-[A-Za-z0-9_-]{16,}|xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}"
    r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"|(?:password|passwd|secret|token|api[_-]?key)\s*[=:]\s*\S+)"
)


def redact_text(text: str) -> str:
    """Replace credential-like substrings in text.

    Args:
        text (str): Free text such as an error message or a log line.

    Returns:
        str: Text with tokens, bearer credentials, and `key=value` secrets replaced by `[REDACTED]`.
    """
    return _SECRET_VALUE.sub(REDACTED, text)


def redact_secrets(value: Any) -> Any:
    """Recursively redact credentials in JSON-compatible data (mandatory, independent of profile lists).

    Args:
        value (Any): JSON-compatible data.

    Returns:
        Any: A sanitized copy: sensitive keys are masked and credential-like strings are replaced.
    """
    if isinstance(value, dict):
        return {
            key: (REDACTED if isinstance(key, str) and _SENSITIVE_KEY.search(key) else redact_secrets(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def _pointer(tokens: list[str]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def _mask_text(node: Any, safe: set[str], tokens: list[str]) -> Any:
    if isinstance(node, dict):
        return {key: _mask_text(item, safe, tokens + [str(key)]) for key, item in node.items()}
    if isinstance(node, list):
        return [_mask_text(item, safe, tokens + [str(index)]) for index, item in enumerate(node)]
    if isinstance(node, str) and _pointer(tokens) not in safe:
        return TEXT_REDACTED
    return node


def _replace_at(data: Any, pointer: str, replacement: str) -> Any:
    tokens = split_pointer(pointer)
    if not tokens:
        return replacement
    found, _ = resolve_pointer(data, pointer)
    if not found:
        return data
    parent_found, parent = resolve_pointer(data, _pointer(tokens[:-1]))
    if not parent_found:
        return data
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = replacement
    elif isinstance(parent, list):
        parent[int(last)] = replacement
    return data


def sanitize_evidence(payload: Any, declaration: Optional[EvidenceDeclaration] = None) -> Any:
    """Sanitize an evidence payload for a trace.

    A non-empty safe-text list masks text outside its pointers. Explicit redaction takes precedence.
    By default all fields are retained subject to credential redaction.

    Args:
        payload (Any): Validated evidence payload.
        declaration (Optional[EvidenceDeclaration]): Evidence declaration with optional trace paths.

    Returns:
        Any: Sanitized deep copy.
    """
    safe = set(declaration.trace_safe_text_paths) if declaration else set()
    masked = json.loads(json.dumps(payload))
    if safe:
        masked = _mask_text(masked, safe, [])
    for pointer in (declaration.trace_redact_paths if declaration else []):
        masked = _replace_at(masked, pointer, REDACTED)
    return redact_secrets(masked)


def sanitize_prompt_sample(value: Any) -> Any:
    """Mask text in a model sample that may echo external evidence."""
    return redact_secrets(_mask_text(value, set(), []))


def trace_uri(operation: Literal["construction", "execution"], invocation_id: str) -> str:
    """Build the trace resource URI.

    Args:
        operation (Literal["construction", "execution"]): Trace kind.
        invocation_id (str): Invocation ID.

    Returns:
        str: `vatuta://traces/policy/{operation}/{invocation_id}`.
    """
    return f"vatuta://traces/policy/{operation}/{invocation_id}"


def _trace_file(directory: str, operation: str, invocation_id: str) -> Path:
    return Path(directory) / operation / invocation_id / "trace.json"


def build_trace(ctx: InvocationContext) -> InvocationTrace:
    """Build a sanitized trace from an invocation context.

    Args:
        ctx (InvocationContext): Context holding stage records.

    Returns:
        InvocationTrace: Trace whose stage inputs, outputs, errors, and LLM samples are credential-redacted.
    """
    stages = [
        stage.model_copy(
            update={
                "input": redact_secrets(stage.input),
                "output": redact_secrets(stage.output),
                "errors": redact_secrets(stage.errors),
                "llm_calls": redact_secrets(stage.llm_calls),
            }
        )
        for stage in ctx.stages
    ]
    return InvocationTrace(
        invocation_id=ctx.invocation_id, operation=ctx.operation, created_at=ctx.created_at, stages=stages
    )


def write_trace(directory: str, ctx: InvocationContext) -> Path:
    """Persist the sanitized trace of an invocation (traces are never auto-deleted).

    Args:
        directory (str): Configured trace directory.
        ctx (InvocationContext): Context to persist.

    Returns:
        Path: The written file.

    Raises:
        OSError: If the trace cannot be written.
        ValueError: If the content cannot be serialized.
    """
    if ctx.operation not in {"construction", "execution"}:
        raise ValueError("Invalid trace operation.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", ctx.invocation_id):
        raise ValueError("Invalid trace invocation ID.")
    root = Path(directory).resolve()
    path = _trace_file(str(root), ctx.operation, ctx.invocation_id)
    if not path.resolve().is_relative_to(root / ctx.operation):
        raise ValueError("Trace path is outside the operation directory.")
    content = json.dumps(build_trace(ctx).model_dump(mode="json"), indent=2, ensure_ascii=False, default=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".trace-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content + "\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def read_trace(directory: str, uri: str) -> InvocationTrace:
    """Read a trace by URI without exposing arbitrary host files.

    Args:
        directory (str): Configured trace directory.
        uri (str): `vatuta://traces/policy/{construction|execution}/{invocation_id}`.

    Returns:
        InvocationTrace: The sanitized trace (redacted again on read).

    Raises:
        TraceResourceError: For a malformed URI, a missing trace, or a path outside the trace directory.
    """
    match = _URI.match(uri)
    if match is None or not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", match.group(2)):
        raise TraceResourceError(f"Invalid trace URI: {redact_text(uri)}")
    root = Path(directory).resolve()
    candidate = _trace_file(directory, match.group(1), match.group(2))
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root / match.group(1)):
        raise TraceResourceError("Trace path is outside the configured trace directory.")
    if not resolved.is_file():
        raise TraceResourceError(f"Trace not found: {uri}")
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
        return InvocationTrace.model_validate(redact_secrets(data))
    except (OSError, ValueError) as exc:
        raise TraceResourceError(f"Trace could not be read: {redact_text(str(exc))}") from exc
