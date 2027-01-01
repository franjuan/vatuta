"""Stage-local compiler, schema, synthetic-test, and live-sample verifiers for authoring stages."""

import re
from typing import Any, Callable, Optional

from pydantic import ValidationError

from vatuta.policy.evidence import require_complete
from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.evidence_sample import EvidenceSample
from vatuta.policy.execution import _evaluate_subject
from vatuta.policy.expression_error import ExpressionError
from vatuta.policy.expressions import (
    compile_cel,
    compile_jsonata,
    evaluate_cel,
    evaluate_completeness,
    extract_argument_template_params,
    run_selection,
)
from vatuta.policy.json_schema import validation_error
from vatuta.policy.models.completeness_test_case import CompletenessTestCase
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.deterministic_criterion import DeterministicCriterion
from vatuta.policy.models.evidence_declaration import EvidenceDeclaration
from vatuta.policy.models.evidence_draft import EvidenceDraft
from vatuta.policy.models.parameter_declaration import ParameterDeclaration
from vatuta.policy.models.selection_test_case import SelectionTestCase
from vatuta.policy.subjects import validate_subjects

_PARAM_REF_PATTERN = re.compile(r"\bparameters\.([A-Za-z_][A-Za-z0-9_]*)\b")
_PARAM_ALIAS_PATTERN = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)\s*:=\s*(?:\$\$\.)?parameters\b")
_TEMPLATE_PARAM_REF = re.compile(r"\{\{?\s*parameters\.([A-Za-z_][A-Za-z0-9_]*)\s*\}?\}")


def referenced_control_parameters(
    evidence: list[EvidenceDeclaration],
    selection: str,
    criterion: dict[str, Any],
) -> set[str]:
    """Return parameter names referenced by evidence bindings, selection (including aliases), or criterion."""
    referenced: set[str] = set()
    for item in evidence:
        for binding in item.arguments.values():
            if binding.parameter is not None:
                referenced.add(binding.parameter)
            elif binding.template is not None:
                referenced.update(extract_argument_template_params(binding.template))
    referenced.update(_PARAM_REF_PATTERN.findall(selection))
    for alias in _PARAM_ALIAS_PATTERN.findall(selection):
        referenced.update(re.findall(rf"\${re.escape(alias)}\.([A-Za-z_][A-Za-z0-9_]*)\b", selection))
    for field in ("expression", "condition", "violation_message"):
        text = criterion.get(field)
        if isinstance(text, str):
            referenced.update(_PARAM_REF_PATTERN.findall(text))
            referenced.update(_TEMPLATE_PARAM_REF.findall(text))
    return referenced


def prune_test_cases(test_cases: dict[str, Any], keep: set[str]) -> dict[str, Any]:
    """Strip unreferenced parameter keys from synthetic `selection_tests` and `criterion_tests`."""
    pruned = dict(test_cases)
    for group in ("selection_tests", "criterion_tests"):
        items = pruned.get(group)
        if isinstance(items, list):
            pruned[group] = [
                (
                    {
                        **case,
                        "parameters": {k: v for k, v in case.get("parameters", {}).items() if k in keep},
                    }
                    if isinstance(case, dict) and isinstance(case.get("parameters"), dict)
                    else case
                )
                for case in items
            ]
    return pruned


def _final_evidence(drafts: list[EvidenceDraft], checks: Any) -> list[EvidenceDeclaration]:
    if not isinstance(checks, dict) or checks.keys() != {draft.name for draft in drafts}:
        raise ValueError("Completeness and trace settings must match the evidence names.")
    fields = {"complete_when", "trace_safe_text_paths", "trace_redact_paths"}
    declarations = []
    for draft in drafts:
        settings = checks[draft.name]
        if not isinstance(settings, dict) or not settings.keys() <= fields:
            raise ValueError("Unexpected field in evidence completeness settings.")
        declarations.append(EvidenceDeclaration.model_validate({**draft.model_dump(mode="json"), **settings}))
    return declarations


def _validate_completeness_coverage(drafts: list[EvidenceDraft], raw_tests: Any) -> list[CompletenessTestCase]:
    if not isinstance(raw_tests, list) or not raw_tests:
        raise ValueError("completeness_tests must be a non-empty list.")
    cases = [CompletenessTestCase.model_validate(item) for item in raw_tests]
    by_name: dict[str, set[bool]] = {draft.name: set() for draft in drafts}
    for case in cases:
        if case.evidence not in by_name:
            raise ValueError(f"Unknown evidence '{case.evidence}' in completeness_tests.")
        by_name[case.evidence].add(case.expected_complete)
    for name, states in by_name.items():
        if states != {True, False}:
            raise ValueError(f"Evidence '{name}' needs both complete (true) and incomplete (false) tests.")
    return cases


def _data_shape(data: Any) -> str:
    if isinstance(data, dict):
        return f"$type(data)='object', keys={sorted(data)}"
    if isinstance(data, list):
        item_keys = sorted(data[0]) if data and isinstance(data[0], dict) else []
        return f"$type(data)='array' (top-level list of {len(data)} items, item_keys={item_keys})"
    return f"$type(data)={type(data).__name__!r}"


_QUOTED_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


def _referenced_evidence_params(decl: EvidenceDeclaration) -> set[str]:
    names: set[str] = set()
    for binding in decl.arguments.values():
        if binding.parameter:
            names.add(binding.parameter)
        elif binding.template:
            names.update(extract_argument_template_params(binding.template))
    return names


def _is_fixed_schema_literal(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    if "const" in schema:
        return True
    enum_vals = schema.get("enum")
    return isinstance(enum_vals, list) and len(enum_vals) == 1


def iter_non_fixed_construction_values(
    parameters: Optional[dict[str, Any]],
) -> list[tuple[str, str]]:
    """Return `(param_name, construction_value)` pairs for non-fixed string parameters (len >= 2)."""
    if not parameters:
        return []
    pairs: list[tuple[str, str]] = []
    for param_name in sorted(parameters):
        raw_param = parameters[param_name]
        if isinstance(raw_param, ParameterDeclaration):
            if not raw_param.has_construction_value or _is_fixed_schema_literal(raw_param.value_schema):
                continue
            val = raw_param.construction_value
        elif isinstance(raw_param, dict):
            if "construction_value" not in raw_param or _is_fixed_schema_literal(raw_param.get("value_schema")):
                continue
            val = raw_param.get("construction_value")
        else:
            continue
        if isinstance(val, str) and len(val) >= 2:
            pairs.append((param_name, val))
    return pairs


def _find_leaks_in_strings(
    texts: list[str],
    parameters: Optional[dict[str, Any]],
) -> list[tuple[str, str]]:
    leaks: list[tuple[str, str]] = []
    if not texts:
        return leaks
    for param_name, val in iter_non_fixed_construction_values(parameters):
        token_re = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(val)}(?![A-Za-z0-9_])")
        if any(token_re.search(text) for text in texts):
            leaks.append((param_name, val))
    return leaks


def find_hardcoded_binding_literals(
    drafts: list[EvidenceDraft],
    parameters: Optional[dict[str, Any]] = None,
) -> list[tuple[str, str, str, str]]:
    """Return `(evidence_name, arg_name, param_name, literal)` for leaked `construction_value` in literal bindings."""
    leaks: list[tuple[str, str, str, str]] = []
    for draft in drafts:
        for arg_name, binding in draft.arguments.items():
            if not binding.has_literal or not isinstance(binding.literal, str):
                continue
            for param_name, val in _find_leaks_in_strings([binding.literal], parameters):
                leaks.append((draft.name, arg_name, param_name, val))
    return leaks


def find_hardcoded_expression_literals(
    expression: str,
    parameters: Optional[dict[str, Any]] = None,
) -> list[tuple[str, str]]:
    """Return `(param_name, literal)` for non-fixed `construction_value` strings inside quoted expression literals."""
    literals = [match.group(0)[1:-1] for match in _QUOTED_LITERAL.finditer(expression)]
    return _find_leaks_in_strings(literals, parameters)


def find_hardcoded_criterion_values(
    criterion: Any,
    parameters: Optional[dict[str, Any]] = None,
) -> list[tuple[str, str, str]]:
    """Return `(field, param_name, literal)` for leaked `construction_value` strings in a criterion object."""
    if not isinstance(criterion, dict):
        return []
    leaks: list[tuple[str, str, str]] = []
    expr = criterion.get("expression")
    if isinstance(expr, str):
        for param_name, val in find_hardcoded_expression_literals(expr, parameters):
            leaks.append(("expression", param_name, val))
    for field in ("condition", "violation_message"):
        text = criterion.get(field)
        if isinstance(text, str):
            for param_name, val in _find_leaks_in_strings([text], parameters):
                leaks.append((field, param_name, val))
    return leaks


def find_hardcoded_construction_values(
    declarations: list[EvidenceDeclaration],
    parameters: Optional[dict[str, Any]] = None,
) -> list[tuple[str, str, str]]:
    """Return `(evidence_name, param_name, literal)` for `construction_value` strings hardcoded in `complete_when`."""
    leaks: list[tuple[str, str, str]] = []
    for decl in declarations:
        for param_name, val in find_hardcoded_expression_literals(decl.complete_when, parameters):
            leaks.append((decl.name, param_name, val))
    return leaks


def verify_completeness_attempt(
    drafts: list[EvidenceDraft],
    evidence_checks: Any,
    completeness_tests: Any,
    samples: Optional[dict[str, EvidenceSample]] = None,
    parameters: Optional[dict[str, Any]] = None,
) -> tuple[Optional[list[EvidenceDeclaration]], Optional[str], Optional[str]]:
    """Verify `EvidenceCompletenessSignature` output against schema, synthetic tests, and live samples."""
    try:
        declarations = _final_evidence(drafts, evidence_checks)
        cases = _validate_completeness_coverage(drafts, completeness_tests)
    except (ValidationError, ValueError, AttributeError) as exc:
        return None, "INVALID_CONTROL", f"Completeness schema/coverage invalid: {exc}"

    leaks = find_hardcoded_construction_values(declarations, parameters)
    if leaks:
        ev_name, param_name, val = leaks[0]
        return (
            None,
            "INVALID_CONTROL",
            f"Evidence '{ev_name}' complete_when hardcodes construction_value '{val}' of parameter '{param_name}'. "
            "Derive scope dynamically from `arguments` without fixed example literals.",
        )

    by_name = {decl.name: decl for decl in declarations}
    for idx, case in enumerate(cases):
        ctx = case.context
        try:
            got = evaluate_completeness(by_name[case.evidence].complete_when, ctx.data, ctx.arguments, ctx.response)
        except ExpressionError as exc:
            return None, "SYNTHETIC_TEST_FAILED", f"completeness_tests[{idx}] ({case.description}) error: {exc}"
        if (got is True) != case.expected_complete:
            return (
                None,
                "SYNTHETIC_TEST_FAILED",
                f"completeness_tests[{idx}] ({case.description}) returned {got!r}, expected {case.expected_complete}.",
            )

    if samples is not None:
        for decl in declarations:
            try:
                require_complete(decl, samples[decl.name])
            except EvidenceError:
                sample = samples[decl.name]
                return (
                    None,
                    "EVIDENCE_INCOMPLETE",
                    f"Live evidence '{decl.name}' failed complete_when ({_data_shape(sample.data)}, "
                    f"arguments={sample.arguments}, response={sample.response}).",
                )
    return declarations, None, None


def _resolve_test_params(
    declarations: dict[str, ParameterDeclaration],
    keep: set[str],
    explicit: dict[str, Any],
) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for name in keep:
        decl = declarations.get(name)
        if decl is None:
            continue
        if name in explicit:
            resolved[name] = explicit[name]
        elif decl.has_default:
            resolved[name] = decl.default
        elif decl.has_construction_value:
            resolved[name] = decl.construction_value
        if name in resolved and validation_error(decl.value_schema, resolved[name]) is not None:
            raise ValueError(f"Invalid synthetic value for parameter '{name}'.")
        if name not in resolved and decl.required:
            raise ValueError(f"Missing synthetic value for parameter '{name}'.")
    return resolved


def _validate_selection_cases(raw_tests: Any) -> list[SelectionTestCase]:
    if not isinstance(raw_tests, list) or not raw_tests:
        raise ValueError("selection_tests must be a non-empty list.")
    cases = [SelectionTestCase.model_validate(item) for item in raw_tests]
    if not any(case.expected_subjects for case in cases):
        raise ValueError("selection_tests needs at least one populated case.")
    if not any(case.expected_outcome == "NOT_APPLICABLE" for case in cases):
        raise ValueError("selection_tests needs at least one NOT_APPLICABLE case.")
    return cases


def verify_selection_attempt(
    selection_expr: Any,
    selection_tests: Any,
    parameters: dict[str, ParameterDeclaration],
    evidence_data: Optional[dict[str, Any]] = None,
    trial_params: Optional[dict[str, Any]] = None,
) -> tuple[Optional[list[dict[str, Any]]], Optional[str], Optional[str]]:
    """Verify `RuleSelectionSignature` JSONata compilation, synthetic cases, and live selection."""
    if not isinstance(selection_expr, str) or not selection_expr.strip():
        return None, "INVALID_CONTROL", "selection must be a non-empty JSONata string."
    try:
        compile_jsonata(selection_expr)
    except ExpressionError as exc:
        return None, "SYNTHETIC_TEST_FAILED", f"Invalid selection JSONata: {exc}"
    try:
        cases = _validate_selection_cases(selection_tests)
    except (ValidationError, ValueError) as exc:
        return None, "INVALID_CONTROL", f"selection_tests invalid: {exc}"

    sel_leaks = find_hardcoded_expression_literals(selection_expr, parameters)
    if sel_leaks:
        param_name, val = sel_leaks[0]
        return (
            None,
            "INVALID_CONTROL",
            f"selection hardcodes construction_value '{val}' of parameter '{param_name}'. "
            "Reference `parameters.<name>` (or `$$.parameters.<name>`) instead.",
        )

    keep = referenced_control_parameters([], selection_expr, {})
    for idx, case in enumerate(cases):
        try:
            params = _resolve_test_params(parameters, keep, case.parameters)
            selected = run_selection(selection_expr, case.mock_evidence, params)
            _, errs = validate_subjects(selected)
        except (ExpressionError, ValueError) as exc:
            return None, "SYNTHETIC_TEST_FAILED", f"selection_tests[{idx}] ({case.description}) failed: {exc}"
        if errs:
            return None, "SYNTHETIC_TEST_FAILED", f"selection_tests[{idx}] invalid subject: {errs[0].message}"
        if case.expected_outcome == "NOT_APPLICABLE" and selected:
            return (
                None,
                "SYNTHETIC_TEST_FAILED",
                f"selection_tests[{idx}] expected NOT_APPLICABLE ([]) but selected {len(selected)} item(s).",
            )
        if case.expected_subjects is not None and selected != case.expected_subjects:
            return (
                None,
                "SYNTHETIC_TEST_FAILED",
                f"selection_tests[{idx}] ({case.description}) mismatch: got {selected!r}, "
                f"expected {case.expected_subjects!r}.",
            )

    if evidence_data is None:
        return [], None, None
    try:
        live = run_selection(selection_expr, evidence_data, trial_params or {})
        subjects, errs = validate_subjects(live)
    except ExpressionError as exc:
        return None, "SYNTHETIC_TEST_FAILED", f"Live selection failed: {exc}"
    if errs:
        return None, "SYNTHETIC_TEST_FAILED", f"Live selection returned invalid subjects: {errs[0].message}"
    return subjects, None, None


def _run_criterion_synthetic_tests(
    control: ControlDefinition,
    lm_provider: Callable[[], Any],
) -> Optional[str]:
    criterion = control.criterion
    try:
        program = compile_cel(criterion.expression) if isinstance(criterion, DeterministicCriterion) else None
    except ExpressionError as exc:
        return f"Invalid CEL expression: {exc}"
    for idx, case in enumerate(control.test_cases.criterion_tests):
        try:
            params = _resolve_test_params(control.parameters, set(control.parameters), case.parameters)
            if program is not None:
                verdict = evaluate_cel(program, case.subject, params)
                state = "COMPLIANT" if verdict else "NON_COMPLIANT"
            else:
                result, errors = _evaluate_subject(control, case.subject, params, None, lm_provider)
                if errors:
                    return f"criterion_tests[{idx}] ({case.description}) failed: {errors[0].message}"
                state = result.state
        except (ExpressionError, ValueError) as exc:
            return f"criterion_tests[{idx}] ({case.description}) error: {exc}"
        if state != case.expected_state:
            return f"criterion_tests[{idx}] ({case.description}) returned {state}, expected {case.expected_state}."
    return None


def _run_live_criterion_trial(
    control: ControlDefinition,
    live_subjects: list[dict[str, Any]],
    trial_params: dict[str, Any],
    lm_provider: Callable[[], Any],
) -> Optional[tuple[str, str]]:
    missing = [
        name
        for name, decl in control.parameters.items()
        if decl.required and not decl.has_default and not decl.has_construction_value
    ]
    if missing:
        return (
            "MISSING_CONSTRUCTION_CONTEXT",
            f"Required parameter(s) {missing} lack default or construction_value for live trial.",
        )
    if not live_subjects:
        control.creation_check = control.creation_check.model_copy(
            update={"trial": "passed", "outcome": "NOT_APPLICABLE"}
        )
        return None
    criterion = control.criterion
    try:
        program = compile_cel(criterion.expression) if isinstance(criterion, DeterministicCriterion) else None
    except ExpressionError as exc:
        return "SYNTHETIC_TEST_FAILED", f"Invalid CEL expression: {exc}"
    for subject in live_subjects:
        try:
            _, errors = _evaluate_subject(control, subject, trial_params, program, lm_provider)
        except ExpressionError as exc:
            return "SYNTHETIC_TEST_FAILED", f"Live criterion failed on subject {subject.get('id')!r}: {exc}"
        if errors:
            return (
                "SYNTHETIC_TEST_FAILED",
                f"Live criterion failed on subject {subject.get('id')!r}: {errors[0].message}",
            )
    control.creation_check = control.creation_check.model_copy(update={"trial": "passed", "criterion_executed": True})
    return None


def verify_criterion_attempt(
    rule: dict[str, Any],
    final_evidence: list[EvidenceDeclaration],
    selection_expr: str,
    criterion_raw: Any,
    test_cases_raw: dict[str, Any],
    parameters_raw: dict[str, Any],
    live_subjects: Optional[list[dict[str, Any]]],
    trial_params: dict[str, Any],
    lm_provider: Callable[[], Any],
) -> tuple[Optional[ControlDefinition], Optional[str], Optional[str]]:
    """Validate `ControlDefinition`, synthetic `criterion_tests`, and optional live-subject trial."""
    raw_crit = criterion_raw if isinstance(criterion_raw, dict) else {}
    crit_leaks = find_hardcoded_criterion_values(raw_crit, parameters_raw)
    if crit_leaks:
        field_name, param_name, val = crit_leaks[0]
        return (
            None,
            "INVALID_CONTROL",
            f"criterion.{field_name} hardcodes construction_value '{val}' of parameter '{param_name}'. "
            "Use `parameters.<name>` in CEL, `{{parameters.<name>}}` in semantic conditions, "
            "and parameter-agnostic phrasing in violation_message.",
        )
    keep = referenced_control_parameters(final_evidence, selection_expr, raw_crit)
    pruned_params = {name: value for name, value in parameters_raw.items() if name in keep}
    pruned_tests = prune_test_cases(test_cases_raw, keep)
    try:
        control = ControlDefinition.model_validate(
            {
                **rule,
                "parameters": pruned_params,
                "evidence": [item.model_dump(mode="json") for item in final_evidence],
                "selection": selection_expr,
                "criterion": criterion_raw,
                "test_cases": pruned_tests,
                "creation_check": {"trial": "skipped", "criterion_executed": False},
            }
        )
    except ValidationError as exc:
        return None, "INVALID_CONTROL", f"Control schema/coverage invalid: {exc}"

    synth_err = _run_criterion_synthetic_tests(control, lm_provider)
    if synth_err is not None:
        return None, "SYNTHETIC_TEST_FAILED", synth_err
    if live_subjects is not None:
        live_err = _run_live_criterion_trial(control, live_subjects, trial_params, lm_provider)
        if live_err is not None:
            return None, live_err[0], live_err[1]
    return control, None, None
