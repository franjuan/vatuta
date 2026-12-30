"""JSONata (selection, discovery, completeness) and CEL (criterion) adapters plus message rendering."""

import json
import re
import string
from typing import Any, Iterator, Optional

import celpy
import jsonata
import re2
from celpy import celtypes
from jsonata.regex_engine import RegexFlags

from vatuta.policy.expression_error import ExpressionError
from vatuta.policy.subjects import normalize_selection

FORBIDDEN_JSONATA_NAMES = frozenset({"now", "millis", "random", "shuffle", "eval"})
JSONATA_TIMEOUT_MS = 60_000
JSONATA_MAX_DEPTH = 200
TRUNCATION_MARKER = "[TRUNCATED]"
_DUNDER = re.compile(r"__")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _re2_engine(pattern: str, flags: RegexFlags) -> Any:
    options = re2.Options()
    options.case_sensitive = not flags.case_insensitive
    options.never_nl = False
    compiled_pattern = f"(?m){pattern}" if flags.multiline else pattern
    try:
        return re2.compile(compiled_pattern, options)
    except re2.error as exc:
        raise ExpressionError(f"Unsupported regular expression '{pattern}': {exc}") from exc


def _child_nodes(node: Any) -> Iterator[Any]:
    for key, value in vars(node).items():
        if key in {"parent", "ancestor"}:
            continue
        yield from _flatten_nodes(value)


def _flatten_nodes(value: Any) -> Iterator[Any]:
    if hasattr(value, "type") and hasattr(value, "id"):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten_nodes(item)


def _forbidden_names(node: Any, seen: Optional[set[int]] = None) -> set[str]:
    seen = seen if seen is not None else set()
    if id(node) in seen:
        return set()
    seen.add(id(node))
    found: set[str] = set()
    if getattr(node, "type", None) == "variable" and getattr(node, "value", None) in FORBIDDEN_JSONATA_NAMES:
        found.add(str(node.value))
    for child in _child_nodes(node):
        found |= _forbidden_names(child, seen)
    return found


def compile_jsonata(expression: str) -> Any:
    """Compile a JSONata expression with bounded runtime, RE2 regexes, and non-deterministic builtins rejected.

    Args:
        expression (str): JSONata source.

    Returns:
        Any: Compiled `jsonata.Jsonata` object.

    Raises:
        ExpressionError: On syntax errors or use of `$now`, `$millis`, `$random`, `$shuffle`, or `$eval`
            (including aliases such as `$f := $now`).
    """
    try:
        compiled = jsonata.Jsonata(expression, _re2_engine, JSONATA_TIMEOUT_MS, JSONATA_MAX_DEPTH)
    except ExpressionError:
        raise
    except Exception as exc:
        raise ExpressionError(f"Invalid JSONata expression: {exc}") from exc
    banned = _forbidden_names(compiled.ast)
    if banned:
        raise ExpressionError(f"Non-deterministic JSONata builtin not allowed: ${sorted(banned)[0]}")
    return compiled


def to_plain_json(value: Any) -> Any:
    """Convert an evaluator result into plain JSON data.

    Args:
        value (Any): Evaluator output.

    Returns:
        Any: JSON-compatible value.

    Raises:
        ExpressionError: If the value is not JSON serializable.
    """
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ExpressionError(f"Expression produced a non-JSON value: {exc}") from exc


def evaluate_jsonata(compiled: Any, data: Any) -> Any:
    """Evaluate a compiled JSONata expression against JSON data.

    Args:
        compiled (Any): Object from `compile_jsonata`.
        data (Any): Root JSON context.

    Returns:
        Any: Plain JSON result (`None` for a missing result).

    Raises:
        ExpressionError: On runtime failure, timeout, or non-JSON output.
    """
    try:
        return to_plain_json(compiled.evaluate(data))
    except ExpressionError:
        raise
    except Exception as exc:
        raise ExpressionError(f"JSONata evaluation failed: {exc}") from exc


def run_selection(expression: str, evidence: dict[str, Any], parameters: dict[str, Any]) -> list[Any]:
    """Run a selection in the existence envelope and normalize the result to a subject list.

    Missing output and `[]` yield an empty list (`NOT_APPLICABLE`). A single object becomes a one-item list.

    Args:
        expression (str): JSONata selection.
        evidence (dict[str, Any]): Normalized evidence by declared name.
        parameters (dict[str, Any]): Resolved parameters of the control.

    Returns:
        list[Any]: Selected items (not yet validated as subjects).

    Raises:
        ExpressionError: On evaluator failure, root `null`, or a root scalar.
    """
    compiled = compile_jsonata(f'($v := ({expression}\n); {{"exists": $exists($v), "value": $v}})')
    envelope = evaluate_jsonata(compiled, {"evidence": evidence, "parameters": parameters})
    if not isinstance(envelope, dict) or not envelope.get("exists"):
        return []
    value = envelope.get("value")
    if value is None:
        raise ExpressionError("Selection returned root null.")
    if not isinstance(value, (dict, list)):
        raise ExpressionError("Selection returned a root scalar; expected an object or a list of objects.")
    return normalize_selection(value)


def truncate_output(text: str, max_bytes: int) -> str:
    """Truncate text to a UTF-8 byte budget, appending a marker inside the budget.

    When the budget is shorter than the marker itself, only the fitting marker prefix is returned.

    Args:
        text (str): Output text.
        max_bytes (int): Maximum total bytes, marker included.

    Returns:
        str: The original text when it fits, otherwise a truncated text ending with the marker.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= len(TRUNCATION_MARKER):
        return TRUNCATION_MARKER[: max(max_bytes, 0)]
    budget = max_bytes - len(TRUNCATION_MARKER.encode("utf-8"))
    return encoded[:budget].decode("utf-8", errors="ignore") + TRUNCATION_MARKER


def run_discovery_query(expression: str, context: dict[str, Any], max_bytes: int) -> str:
    """Run one bounded discovery query and return an observation string for the model.

    Args:
        expression (str): JSONata query over `{"evidence", "parameters"}`.
        context (dict[str, Any]): The root context.
        max_bytes (int): Output byte budget.

    Returns:
        str: JSON output, `missing`, or `ERROR: ...`, truncated to the budget.
    """
    wrapped = f'($v := ({expression}\n); {{"exists": $exists($v), "value": $v}})'
    try:
        envelope = evaluate_jsonata(compile_jsonata(wrapped), context)
    except ExpressionError as exc:
        return truncate_output(f"ERROR: {exc}", max_bytes)
    if not isinstance(envelope, dict) or not envelope.get("exists"):
        return truncate_output("missing", max_bytes)
    return truncate_output(json.dumps(envelope.get("value"), ensure_ascii=False, sort_keys=True), max_bytes)


def evaluate_completeness(expression: str, data: Any, arguments: dict[str, Any], response: Any) -> Optional[bool]:
    """Evaluate an evidence declaration's `complete_when` expression strictly.

    Args:
        expression (str): JSONata boolean over `{data, arguments, response}`.
        data (Any): Normalized evidence payload.
        arguments (dict[str, Any]): Resolved tool arguments.
        response (Any): Serialized MCP response.

    Returns:
        Optional[bool]: `True` complete, `False` incomplete, `None` when the result is not a strict boolean.
    """
    try:
        result = evaluate_jsonata(
            compile_jsonata(expression), {"data": data, "arguments": arguments, "response": response}
        )
    except ExpressionError:
        return None
    return result if isinstance(result, bool) else None


def compile_cel(expression: str) -> Any:
    """Compile a CEL expression once per control.

    Args:
        expression (str): CEL source over `subject` and `parameters`.

    Returns:
        Any: Runnable CEL program.

    Raises:
        ExpressionError: On parse errors.
    """
    environment = celpy.Environment()
    try:
        return environment.program(environment.compile(expression))
    except Exception as exc:
        raise ExpressionError(f"Invalid CEL expression: {exc}") from exc


def evaluate_cel(program: Any, subject: dict[str, Any], parameters: dict[str, Any]) -> bool:
    """Evaluate a compiled CEL criterion for one subject; only a strict boolean is accepted.

    Args:
        program (Any): Program from `compile_cel`.
        subject (dict[str, Any]): Validated subject.
        parameters (dict[str, Any]): Resolved parameters of the control.

    Returns:
        bool: `True` for compliant, `False` for non-compliant.

    Raises:
        ExpressionError: On evaluation failure or a non-boolean result.
    """
    activation = {"subject": celpy.json_to_cel(subject), "parameters": celpy.json_to_cel(parameters)}
    try:
        result = program.evaluate(activation)
    except Exception as exc:
        raise ExpressionError(f"CEL evaluation failed: {exc}") from exc
    if isinstance(result, celtypes.BoolType):
        return bool(result)
    raise ExpressionError(f"CEL criterion returned a non-boolean value of type {type(result).__name__}.")


def _lookup(data: Any, tokens: list[str], label: str) -> Any:
    current = data
    for token in tokens:
        if not isinstance(current, dict) or token not in current:
            raise ExpressionError(f"Template field '{label}' is missing.")
        current = current[token]
    return current


def _format_value(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _resolve_field(field: str, subject: dict[str, Any], parameters: dict[str, Any]) -> str:
    if not field or any(ch in field for ch in "[](){}!:") or _DUNDER.search(field) or field.startswith("."):
        raise ExpressionError(f"Invalid template placeholder '{{{field}}}'.")
    tokens = field.split(".")
    if any(not token for token in tokens):
        raise ExpressionError(f"Invalid template placeholder '{{{field}}}'.")
    if tokens[0] == "parameters" and len(tokens) > 1:
        return _format_value(_lookup(parameters, tokens[1:], field))
    if tokens[0] == "subject" and len(tokens) > 1:
        return _format_value(_lookup(subject, tokens[1:], field))
    return _format_value(_lookup(subject, tokens, field))


def _template_fields(template: str) -> list[tuple[str, Optional[str], Optional[str], Optional[str]]]:
    try:
        return list(string.Formatter().parse(template))
    except ValueError as exc:
        raise ExpressionError(f"Invalid violation_message template: {exc}") from exc


def validate_template_syntax(template: str) -> None:
    """Check a violation message template without data.

    Args:
        template (str): Format template.

    Raises:
        ExpressionError: On unbalanced braces, conversions, format specs, or unsafe placeholders.
    """
    for literal, field, spec, conversion in _template_fields(template):
        del literal
        if field is None:
            continue
        if spec or conversion:
            raise ExpressionError(f"Format specs and conversions are not allowed in '{{{field}}}'.")
        if not field or any(ch in field for ch in "[](){}!:") or _DUNDER.search(field):
            raise ExpressionError(f"Invalid template placeholder '{{{field}}}'.")


def extract_argument_template_params(template: str) -> tuple[str, ...]:
    """Validate an MCP argument string template and return referenced parameter names.

    Only bare `{param_name}` placeholders matching `^[A-Za-z_][A-Za-z0-9_]*$` are allowed.
    At least one placeholder is required. Conversions, format specs, indexing, dots, and
    dunder names are rejected. Literal braces use `{{` and `}}`.

    Args:
        template (str): Argument template string.

    Returns:
        tuple[str, ...]: Ordered, deduplicated parameter names referenced in the template.

    Raises:
        ExpressionError: If template syntax or any placeholder is invalid.
    """
    if not isinstance(template, str) or not template.strip():
        raise ExpressionError("Argument template must be a non-empty string.")
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise ExpressionError(f"Invalid argument template: {exc}") from exc
    params: list[str] = []
    for _literal, field, spec, conversion in parsed:
        if field is None:
            continue
        if spec or conversion:
            raise ExpressionError(f"Format specs and conversions are not allowed in '{{{field}}}'.")
        if not _IDENTIFIER.match(field) or _DUNDER.search(field):
            raise ExpressionError(f"Invalid argument template placeholder '{{{field}}}'.")
        if field not in params:
            params.append(field)
    if not params:
        raise ExpressionError("Argument template must reference at least one parameter placeholder.")
    return tuple(params)


def render_argument_template(template: str, parameters: dict[str, Any]) -> str:
    """Render a validated MCP argument template with scalar parameter values.

    Args:
        template (str): Validated argument template string.
        parameters (dict[str, Any]): Resolved control parameter values.

    Returns:
        str: Rendered argument string.

    Raises:
        ExpressionError: If syntax is invalid, a parameter is missing, or its value is non-scalar.
    """
    extract_argument_template_params(template)
    pieces: list[str] = []
    for literal, field, _spec, _conversion in string.Formatter().parse(template):
        pieces.append(literal)
        if field is None:
            continue
        if field not in parameters:
            raise ExpressionError(f"Missing parameter '{field}' required by argument template.")
        value = parameters[field]
        if isinstance(value, bool):
            pieces.append("true" if value else "false")
        elif isinstance(value, (str, int, float)):
            pieces.append(str(value))
        else:
            raise ExpressionError(f"Parameter '{field}' must be a scalar value for argument template interpolation.")
    return "".join(pieces)


def render_violation_message(template: str, subject: dict[str, Any], parameters: dict[str, Any]) -> str:
    """Render a violation message template safely over the subject and resolved parameters.

    Supports direct keys (`{descriptive_id}`), nested paths, `{subject.<path>}`, and `{parameters.<name>}`.
    Literal braces use `{{` and `}}`, and JSON `null` renders as `null`. No expression evaluation, method calls,
    or attribute traversal is performed.

    Args:
        template (str): `criterion.violation_message`.
        subject (dict[str, Any]): The original validated subject.
        parameters (dict[str, Any]): The control's resolved parameters.

    Returns:
        str: The rendered, non-empty message.

    Raises:
        ExpressionError: On invalid syntax, a missing field or parameter, or an empty result.
    """
    validate_template_syntax(template)
    pieces: list[str] = []
    for literal, field, _spec, _conversion in _template_fields(template):
        pieces.append(literal)
        if field is not None:
            pieces.append(_resolve_field(field, subject, parameters))
    rendered = "".join(pieces)
    if not rendered.strip():
        raise ExpressionError("Rendered violation_message is empty.")
    return rendered
