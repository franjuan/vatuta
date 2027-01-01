"""Offline DSPy evaluation metrics with actionable feedback for GEPA and dspy.Evaluate."""

from typing import Any

from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

from vatuta.policy.authoring_verifier import (
    _final_evidence,
    find_hardcoded_binding_literals,
    find_hardcoded_construction_values,
    find_hardcoded_criterion_values,
    find_hardcoded_expression_literals,
)
from vatuta.policy.creation import (
    _bindings_from_prediction,
    _parse_parameters,
    _rule,
    _validate_selected_tools,
)
from vatuta.policy.expressions import (
    compile_cel,
    evaluate_cel,
    evaluate_completeness,
    render_argument_template,
    run_discovery_query,
    run_selection,
)
from vatuta.policy.json_schema import validation_error
from vatuta.policy.models.completeness_test_case import CompletenessTestCase
from vatuta.policy.models.criterion_test_case import CriterionTestCase
from vatuta.policy.models.deterministic_criterion import DeterministicCriterion
from vatuta.policy.models.evidence_draft import EvidenceDraft
from vatuta.policy.models.policy_create_request import PolicyCreateRequest
from vatuta.policy.models.selection_test_case import SelectionTestCase
from vatuta.policy.models.semantic_criterion import SemanticCriterion
from vatuta.policy.subjects import validate_subjects


def _fb(score: float, reasons: list[str]) -> ScoreWithFeedback:
    clamped = round(max(0.0, min(1.0, score)), 4)
    msg = "; ".join(reasons) if reasons else "All checks passed."
    return ScoreWithFeedback(score=clamped, feedback=msg)


def score_decomposition(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `PolicyDecompositionSignature` on excerpt anchoring, IDs, and rule coverage."""
    rules = getattr(pred, "rules", None)
    if not isinstance(rules, list) or not rules:
        return _fb(0.0, ["`rules` must be a non-empty list."])
    req = PolicyCreateRequest(policy_text=gold.policy_text, policy_id="eval")
    reasons: list[str] = []
    valid = 0
    ids: list[str] = []
    for idx, raw in enumerate(rules):
        try:
            parsed = _rule(raw, req, "eval")
            valid += 1
            ids.append(parsed["id"])
        except Exception as exc:
            reasons.append(f"Rule {idx} invalid: {exc}")
    schema_score = 0.40 * (valid / len(rules))
    unique_score = 0.10 if len(set(ids)) == len(rules) else 0.0
    expected = getattr(gold, "expected_rule_count", None)
    if isinstance(expected, int) and expected > 0:
        diff = abs(len(rules) - expected)
        count_score = max(0.0, 0.50 * (1.0 - diff / max(expected, len(rules))))
        if diff:
            reasons.append(f"Expected {expected} atomic rule(s), got {len(rules)}.")
    else:
        count_score = 0.50 if valid == len(rules) else 0.0
    return _fb(schema_score + unique_score + count_score, reasons)


def _resolve_trial_args(params: dict[str, Any]) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for name, decl in params.items():
        if decl.has_construction_value:
            resolved[name] = decl.construction_value
        elif decl.has_default:
            resolved[name] = decl.default
    return resolved


def _check_draft_schema(
    draft: EvidenceDraft,
    schemas: dict[str, Any],
    resolved_args: dict[str, Any],
    reasons: list[str],
) -> bool:
    live = schemas.get(f"{draft.server}.{draft.tool}") or schemas.get(draft.tool)
    concrete: dict[str, Any] = {}
    missing = False
    for arg_name, binding in draft.arguments.items():
        if binding.has_literal:
            concrete[arg_name] = binding.literal
        elif binding.parameter is not None and binding.parameter in resolved_args:
            concrete[arg_name] = resolved_args[binding.parameter]
        elif binding.template is not None:
            try:
                concrete[arg_name] = render_argument_template(binding.template, resolved_args)
            except Exception as exc:
                missing = True
                reasons.append(f"Template error for argument '{arg_name}': {exc}")
        else:
            missing = True
            reasons.append(f"Missing trial/default value for parameter '{binding.parameter}'.")
    if missing:
        return False
    if not isinstance(live, dict):
        return True
    err = validation_error(live, concrete)
    if err is None:
        return True
    reasons.append(f"{draft.tool} arguments violate live inputSchema: {err}")
    return False


def _tool_overlap_score(drafts: list[EvidenceDraft], expected_tools: set[str], reasons: list[str]) -> float:
    if not expected_tools:
        return 0.20
    actual_tools = {f"{d.server}.{d.tool}" for d in drafts}
    overlap = len(actual_tools & expected_tools) / len(expected_tools | actual_tools)
    if actual_tools != expected_tools:
        reasons.append(f"Expected tools {sorted(expected_tools)}, got {sorted(actual_tools)}.")
    return 0.20 * overlap


def score_policy_parameters(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `PolicyParametersSignature` on schema validity and expected parameter overlap."""
    raw = getattr(pred, "parameters", None)
    try:
        params = _parse_parameters(raw, "policy_parameters")
    except Exception as exc:
        return _fb(0.0, [f"Invalid preliminary parameters: {exc}"])
    expected = set(getattr(gold, "expected_parameters", []) or [])
    if not expected:
        return _fb(1.0, [])
    actual = set(params)
    overlap = len(actual & expected) / len(actual | expected)
    reasons: list[str] = []
    if actual != expected:
        reasons.append(f"Expected parameters {sorted(expected)}, got {sorted(actual)}.")
    return _fb(0.50 + 0.50 * overlap, reasons)


def score_rule_tool_selection(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `RuleToolSelectionSignature` on authorization and expected tool overlap."""
    tools = getattr(gold, "tools", {})
    try:
        pairs = _validate_selected_tools(getattr(pred, "selected_tools", None), tools, "eval")
    except Exception as exc:
        return _fb(0.0, [f"Invalid selected tools: {exc}"])
    expected = set(getattr(gold, "expected_tools", []) or [])
    actual = {f"{s}.{t}" for s, t in pairs}
    reasons: list[str] = []
    if not expected:
        return _fb(1.0, [])
    overlap = len(actual & expected) / len(actual | expected)
    if actual != expected:
        reasons.append(f"Expected tools {sorted(expected)}, got {sorted(actual)}.")
    return _fb(0.40 + 0.60 * overlap, reasons)


def score_rule_evidence_bindings(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `RuleEvidenceBindingsSignature` on binding validity, RE2 rules, and live schemas."""
    tools = getattr(gold, "tools", {})
    catalog_raw = getattr(gold, "catalog", {}) or {}
    try:
        catalog = _parse_parameters(catalog_raw, "evidence_bindings")
        selected = _validate_selected_tools(getattr(gold, "selected_tools", None), tools, "eval")
        params, _new_params, drafts = _bindings_from_prediction(pred, "eval", catalog, tools, set(selected))
    except Exception as exc:
        return _fb(0.0, [f"Invalid evidence bindings: {exc}"])

    reasons: list[str] = []
    binding_leaks = find_hardcoded_binding_literals(drafts, params)
    for ev_name, arg_name, param_name, val in binding_leaks:
        reasons.append(
            f"Evidence '{ev_name}' argument '{arg_name}' hardcodes construction_value '{val}' "
            f"of parameter '{param_name}'."
        )
    schemas = getattr(gold, "live_schemas", {})
    resolved_args = _resolve_trial_args(params)
    schema_ok = sum(1 for draft in drafts if _check_draft_schema(draft, schemas, resolved_args, reasons))
    expected_tools = set(getattr(gold, "expected_tools", []) or [])
    score = 0.40 + 0.40 * (schema_ok / len(drafts)) + _tool_overlap_score(drafts, expected_tools, reasons)
    if binding_leaks:
        score = min(score, 0.40)
    return _fb(score, reasons)


def _score_discovery_loop(observations: list[Any], done: bool) -> ScoreWithFeedback:
    if not observations and not done:
        return _fb(0.0, ["Discovery did not finish or run any valid queries."])
    errors = [obs for obs in observations if "error" in str(obs.get("result", "")).lower()]
    truncated = [obs for obs in observations if "[TRUNCATED]" in str(obs.get("result", ""))]
    denom = max(1, len(observations))
    score = 0.40 * (1.0 - len(errors) / denom) + (0.30 if done else 0.0) + 0.30 * (1.0 - len(truncated) / denom)
    reasons: list[str] = []
    if errors:
        reasons.append(f"{len(errors)} discovery query(ies) returned errors.")
    if not done:
        reasons.append("Discovery exhausted budget without setting done=True.")
    if truncated:
        reasons.append(f"{len(truncated)} observation(s) were truncated.")
    return _fb(score, reasons)


def _score_discovery_step(gold: Any, pred: Any) -> ScoreWithFeedback:
    if getattr(pred, "done", None) is True:
        return _fb(1.0, [])
    query = getattr(pred, "query", "")
    if not isinstance(query, str) or not query.strip():
        return _fb(0.0, ["Empty discovery query when done is False."])
    evidence = getattr(gold, "mock_evidence", {})
    out = run_discovery_query(query, {"evidence": evidence, "parameters": {}}, 4096)
    if out.startswith("Query error") or "[TRUNCATED]" in out:
        return _fb(0.2, [f"Discovery query issue: {out[:160]}"])
    return _fb(1.0, [])


def score_discovery(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `EvidenceDiscoveryModule` (or single step) on query validity, termination, and coverage."""
    observations = getattr(pred, "observations", None)
    if isinstance(observations, list):
        return _score_discovery_loop(observations, bool(getattr(pred, "done", False)))
    return _score_discovery_step(gold, pred)


def _eval_self_completeness_case(idx: int, raw: Any, by_name: dict[str, Any], reasons: list[str]) -> bool:
    try:
        case = CompletenessTestCase.model_validate(raw)
        res = evaluate_completeness(
            by_name[case.evidence].complete_when,
            case.context.data,
            case.context.arguments,
            case.context.response,
        )
        if (res is True) == case.expected_complete:
            return True
        reasons.append(f"Self completeness_test[{idx}] ({case.description}) returned {res!r}.")
    except Exception as exc:
        reasons.append(f"Self completeness_test[{idx}] invalid: {exc}")
    return False


def _eval_gold_completeness(gold_cases: list[dict[str, Any]], by_name: dict[str, Any], reasons: list[str]) -> float:
    passed = 0
    for case in gold_cases:
        res = evaluate_completeness(
            by_name[case["evidence"]].complete_when, case["data"], case["arguments"], case["response"]
        )
        if (res is True) == bool(case["expected_complete"]):
            passed += 1
        else:
            reasons.append(f"Gold completeness case '{case.get('description', '')}' got {res!r}.")
    return passed / len(gold_cases)


def score_completeness(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `EvidenceCompletenessSignature` on schema, Pointers, and synthetic + gold completeness cases."""
    drafts = [EvidenceDraft.model_validate(item) for item in getattr(gold, "evidence", [])]
    checks = getattr(pred, "evidence_checks", None)
    if not isinstance(checks, dict):
        return _fb(0.0, ["`evidence_checks` must be a dict."])
    try:
        decls = _final_evidence(drafts, checks)
    except Exception as exc:
        return _fb(0.0, [f"Invalid evidence_checks (schema/JSONata/RFC6901 pointer): {exc}"])
    tests = getattr(pred, "completeness_tests", None)
    if not isinstance(tests, list) or not tests:
        return _fb(0.2, ["Missing completeness_tests."])

    reasons: list[str] = []
    leaks = find_hardcoded_construction_values(decls, getattr(gold, "parameters", None))
    for ev_name, param_name, val in leaks:
        reasons.append(
            f"Evidence '{ev_name}' complete_when hardcodes construction_value '{val}' of parameter '{param_name}'."
        )
    by_name = {d.name: d for d in decls}
    passed_self = sum(1 for idx, raw in enumerate(tests) if _eval_self_completeness_case(idx, raw, by_name, reasons))
    self_ratio = passed_self / len(tests)
    gold_cases = getattr(gold, "gold_completeness_cases", []) or []
    gold_ratio = _eval_gold_completeness(gold_cases, by_name, reasons) if gold_cases else self_ratio
    score = 0.20 + 0.40 * self_ratio + 0.40 * gold_ratio
    if leaks:
        score = min(score, 0.40)
    return _fb(score, reasons)


def _eval_self_selection_case(idx: int, raw: Any, expr: str, reasons: list[str]) -> bool:
    try:
        case = SelectionTestCase.model_validate(raw)
        selected = run_selection(expr, case.mock_evidence, case.parameters)
        _, errs = validate_subjects(selected)
        if errs:
            reasons.append(f"selection_tests[{idx}] invalid subjects: {errs[0].message}")
            return False
        if case.expected_outcome == "NOT_APPLICABLE" and not selected:
            return True
        if case.expected_subjects is not None and selected == case.expected_subjects:
            return True
        reasons.append(f"selection_tests[{idx}] mismatch between selected and expected_subjects.")
    except Exception as exc:
        reasons.append(f"selection_tests[{idx}] failed: {exc}")
    return False


def _eval_gold_selection_case(case: dict[str, Any], expr: str, reasons: list[str]) -> bool:
    try:
        selected = run_selection(expr, case["mock_evidence"], case.get("parameters", {}))
        _, errs = validate_subjects(selected)
        required_fields = set(case.get("required_fields", []))
        has_fields = all(required_fields <= set(s) for s in selected) if required_fields else True
        if not errs and len(selected) == case["expected_count"] and has_fields:
            return True
        reasons.append(
            f"Gold selection '{case.get('description', '')}': count={len(selected)} "
            f"(expected {case['expected_count']}), fields_ok={has_fields}."
        )
    except Exception as exc:
        reasons.append(f"Gold selection '{case.get('description', '')}' raised: {exc}")
    return False


def score_selection(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `RuleSelectionSignature` on JSONata selection, subject identity, and exact field projection."""
    expr = getattr(pred, "selection", None)
    tests = getattr(pred, "selection_tests", None)
    if not isinstance(expr, str) or not expr.strip():
        return _fb(0.0, ["Missing non-empty JSONata `selection` expression."])
    if not isinstance(tests, list) or not tests:
        return _fb(0.1, ["Missing `selection_tests`."])

    reasons: list[str] = []
    sel_leaks = find_hardcoded_expression_literals(expr, getattr(gold, "parameters", None))
    for param_name, val in sel_leaks:
        reasons.append(f"selection hardcodes construction_value '{val}' of parameter '{param_name}'.")
    passed_self = sum(1 for idx, raw in enumerate(tests) if _eval_self_selection_case(idx, raw, expr, reasons))
    self_ratio = passed_self / len(tests)
    gold_cases = getattr(gold, "gold_selection_cases", []) or []
    if gold_cases:
        passed_gold = sum(1 for case in gold_cases if _eval_gold_selection_case(case, expr, reasons))
        gold_ratio = passed_gold / len(gold_cases)
    else:
        gold_ratio = self_ratio
    score = 0.15 + 0.35 * self_ratio + 0.50 * gold_ratio
    if sel_leaks:
        score = min(score, 0.40)
    return _fb(score, reasons)


def _parse_criterion(raw_crit: dict[str, Any]) -> DeterministicCriterion | SemanticCriterion:
    if raw_crit.get("mode") == "deterministic":
        return DeterministicCriterion.model_validate(raw_crit)
    return SemanticCriterion.model_validate(raw_crit)


def _eval_self_criterion_case(idx: int, raw_case: Any, program: Any, reasons: list[str]) -> bool:
    try:
        case = CriterionTestCase.model_validate(raw_case)
        if program is None:
            return True
        verdict = evaluate_cel(program, case.subject, case.parameters)
        expected_compliant = case.expected_state == "COMPLIANT"
        if bool(verdict) is expected_compliant:
            return True
        reasons.append(f"criterion_tests[{idx}] returned {verdict} for {case.expected_state}.")
    except Exception as exc:
        reasons.append(f"criterion_tests[{idx}] failed (note cel-python rejects map != null): {exc}")
    return False


def _eval_gold_criterion_subject(case: dict[str, Any], program: Any, reasons: list[str]) -> bool:
    try:
        verdict = evaluate_cel(program, case["subject"], case.get("parameters", {}))
        expected = case["expected_state"] == "COMPLIANT"
        if verdict is expected:
            return True
        reasons.append(f"Gold subject '{case.get('description', '')}': got {verdict}, expected {expected}.")
    except Exception as exc:
        reasons.append(f"Gold subject '{case.get('description', '')}' raised: {exc}")
    return False


def score_criterion(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `RuleCriterionSignature` on schema, CEL compilation, null-map safety, and subject field alignment."""
    raw_crit = getattr(pred, "criterion", None)
    raw_tests = getattr(pred, "criterion_tests", None)
    if not isinstance(raw_crit, dict):
        return _fb(0.0, ["`criterion` must be an object."])
    try:
        crit = _parse_criterion(raw_crit)
    except Exception as exc:
        return _fb(0.0, [f"Invalid criterion schema: {exc}"])
    if not isinstance(raw_tests, list) or not raw_tests:
        return _fb(0.15, ["Missing `criterion_tests`."])

    program = None
    if isinstance(crit, DeterministicCriterion):
        try:
            program = compile_cel(crit.expression)
        except Exception as exc:
            return _fb(0.25, [f"CEL compilation failed: {exc}"])

    reasons: list[str] = []
    crit_leaks = find_hardcoded_criterion_values(raw_crit, getattr(gold, "parameters", None))
    for field_name, param_name, val in crit_leaks:
        reasons.append(f"criterion.{field_name} hardcodes construction_value '{val}' of parameter '{param_name}'.")
    passed_self = sum(1 for idx, raw in enumerate(raw_tests) if _eval_self_criterion_case(idx, raw, program, reasons))
    self_ratio = passed_self / len(raw_tests)
    gold_subjects = getattr(gold, "gold_subjects", []) or []
    if gold_subjects and program is not None:
        passed_gold = sum(1 for item in gold_subjects if _eval_gold_criterion_subject(item, program, reasons))
        gold_ratio = passed_gold / len(gold_subjects)
    else:
        gold_ratio = self_ratio
    score = 0.40 + 0.30 * self_ratio + 0.30 * gold_ratio
    if crit_leaks:
        score = min(score, 0.40)
    return _fb(score, reasons)


def score_semantic_criterion(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `SemanticCriterionSignature` with hard security correlation invariant."""
    ref_out = getattr(pred, "subject_ref_result", None)
    verdict = getattr(pred, "verdict", None)
    if ref_out != gold.subject_ref:
        return _fb(0.0, [f"Correlation token mismatch: expected {gold.subject_ref!r}, got {ref_out!r}."])
    if type(verdict) is not bool:
        return _fb(0.0, [f"`verdict` must be strict boolean, got {type(verdict).__name__}."])
    expected = bool(gold.expected_verdict)
    if verdict == expected:
        return _fb(1.0, [])
    return _fb(0.3, [f"Verdict mismatch: expected {expected}, got {verdict}."])


def _extract_control_ids(chosen: list[Any]) -> set[str]:
    return {str(item["id"]) for item in chosen if isinstance(item, dict) and isinstance(item.get("id"), str)}


def score_guided_rule_selection(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `GuidedRuleSelectionModule` / `PolicyCheckRuleSelectionSignature` on F1 over expected control IDs."""
    if getattr(pred, "done", False) is not True:
        return _fb(0.0, ["Did not confirm selection with done=True."])
    chosen = getattr(pred, "selected_controls", [])
    if not isinstance(chosen, list) or not chosen:
        return _fb(0.0, ["Empty or invalid selected_controls."])
    actual_ids = _extract_control_ids(chosen)
    expected_ids = set(getattr(gold, "expected_control_ids", []) or [])
    if not expected_ids:
        return _fb(1.0 if actual_ids else 0.0, [])
    tp = len(actual_ids & expected_ids)
    if tp == 0:
        return _fb(0.0, [f"Selected {sorted(actual_ids)}, expected {sorted(expected_ids)}."])
    f1 = 2 * tp / (len(actual_ids) + len(expected_ids))
    reasons = [] if actual_ids == expected_ids else [f"Selected {sorted(actual_ids)}, expected {sorted(expected_ids)}."]
    return _fb(f1, reasons)


def _diff_parameter_reasons(values: dict[str, Any], expected: dict[str, Any]) -> tuple[list[str], int]:
    extra = sorted(set(values) - set(expected))
    missing = sorted(set(expected) - set(values))
    wrong = sorted(k for k in set(values) & set(expected) if values[k] != expected[k])
    reasons: list[str] = []
    if extra:
        reasons.append(f"Hallucinated keys: {extra}")
    if missing:
        reasons.append(f"Missing keys: {missing}")
    if wrong:
        reasons.append(f"Wrong values for keys: {wrong}")
    return reasons, len(extra)


def score_parameter_extraction(
    gold: Any, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None
) -> ScoreWithFeedback:
    """Score `PolicyCheckParameterExtractionSignature` on exact match without hallucinated keys."""
    values = pred["values"] if hasattr(pred, "keys") and "values" in pred else getattr(pred, "values", None)
    if not isinstance(values, dict):
        return _fb(0.0, ["`values` must be a dict."])
    expected = dict(getattr(gold, "expected_values", {}) or {})
    if values == expected:
        return _fb(1.0, [])
    reasons, extra_count = _diff_parameter_reasons(values, expected)
    correct = sum(1 for k, v in expected.items() if values.get(k) == v)
    denom = max(len(expected), len(values), 1)
    return _fb(0.25 + 0.75 * (correct / denom) - 0.15 * extra_count, reasons)


METRIC_REGISTRY: dict[str, Any] = {
    "PolicyDecompositionSignature": score_decomposition,
    "PolicyParametersSignature": score_policy_parameters,
    "RuleToolSelectionSignature": score_rule_tool_selection,
    "RuleEvidenceBindingsSignature": score_rule_evidence_bindings,
    "EvidenceDiscoverySignature": score_discovery,
    "EvidenceCompletenessSignature": score_completeness,
    "RuleSelectionSignature": score_selection,
    "RuleCriterionSignature": score_criterion,
    "SemanticCriterionSignature": score_semantic_criterion,
    "PolicyCheckRuleSelectionSignature": score_guided_rule_selection,
    "PolicyCheckParameterExtractionSignature": score_parameter_extraction,
}
