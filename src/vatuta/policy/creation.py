"""Construct controls from policy text in validated authoring stages."""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from vatuta.mcp.config import MCPServerConfig
from vatuta.metrics.policy_metrics import record_creation_attempt, record_llm_validation_error
from vatuta.policy.authoring_verifier import (
    find_hardcoded_binding_literals,
    verify_completeness_attempt,
    verify_criterion_attempt,
    verify_selection_attempt,
)
from vatuta.policy.config import PolicyConfig
from vatuta.policy.evidence import EvidenceCollector
from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.evidence_sample import EvidenceSample
from vatuta.policy.execution import _evaluate_subject
from vatuta.policy.expression_error import ExpressionError
from vatuta.policy.expressions import (
    compile_cel,
    evaluate_completeness,
    extract_argument_template_params,
    run_discovery_query,
    run_selection,
)
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.json_schema import canonical_json, has_safe_interpolation_constraint, validation_error
from vatuta.policy.launch_safeguards import check_launch_safeguards
from vatuta.policy.llm_runner import run_signature
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.deterministic_criterion import DeterministicCriterion
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.evidence_declaration import EvidenceDeclaration
from vatuta.policy.models.evidence_draft import EvidenceDraft
from vatuta.policy.models.parameter_declaration import ParameterDeclaration
from vatuta.policy.models.policy_create_request import PolicyCreateRequest
from vatuta.policy.models.policy_create_result import PolicyCreateResult
from vatuta.policy.policy_error import PolicyError
from vatuta.policy.semantic import _sanitize
from vatuta.policy.server_unavailable_error import ServerUnavailableError
from vatuta.policy.signatures.evidence_completeness import EvidenceCompletenessSignature
from vatuta.policy.signatures.evidence_discovery import EvidenceDiscoverySignature
from vatuta.policy.signatures.policy_decomposition import PolicyDecompositionSignature
from vatuta.policy.signatures.policy_parameters import PolicyParametersSignature
from vatuta.policy.signatures.rule_criterion import RuleCriterionSignature
from vatuta.policy.signatures.rule_evidence_bindings import RuleEvidenceBindingsSignature
from vatuta.policy.signatures.rule_selection import RuleSelectionSignature
from vatuta.policy.signatures.rule_tool_selection import RuleToolSelectionSignature
from vatuta.policy.subjects import validate_subjects
from vatuta.policy.trace import redact_secrets, sanitize_evidence


def _error(code: str, message: str) -> PolicyError:
    return PolicyError([ErrorDetail(code=code, stage="decomposition", message=message)], 1)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _rule(raw: Any, request: PolicyCreateRequest, policy_id: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise _error("INVALID_RULE", "The decomposed rule must be an object.")
    rule_id, description, excerpt, inferred = (
        raw.get(key) for key in ("rule_id", "description", "excerpt", "inferred_tags")
    )
    if not isinstance(rule_id, str) or not isinstance(description, str) or not isinstance(excerpt, str):
        raise _error("INVALID_RULE", "The decomposed rule requires an ID, description, and excerpt.")
    if not all(value.strip() for value in (rule_id, description, excerpt)):
        raise _error("INVALID_RULE", "The decomposed rule requires an ID, description, and excerpt.")
    if excerpt not in request.policy_text and " ".join(excerpt.split()) not in " ".join(request.policy_text.split()):
        raise _error("INVALID_POLICY_EXCERPT", "The rule excerpt does not occur in the original policy.")
    if not isinstance(inferred, list) or any(not isinstance(tag, str) or not tag.strip() for tag in inferred):
        raise _error("INVALID_RULE", "The inferred tags must be non-empty strings.")
    slug = _slug(rule_id)
    if not slug:
        raise _error("INVALID_RULE", "The rule ID cannot be converted to a valid slug.")
    control_id = slug if slug == policy_id or slug.startswith(policy_id + "-") else f"{policy_id}-{slug}"
    tags = list(dict.fromkeys(tag.strip() for tag in [*request.tags, *inferred]))
    return {
        "id": control_id,
        "description": description,
        "tags": tags,
        "source": {"policy": policy_id, "rule": slug, "excerpt": excerpt},
    }


def decompose_policy(request: PolicyCreateRequest, ctx: InvocationContext, lm: Any) -> list[dict[str, Any]]:
    """Extract atomic rules and validate their provenance and unique identifiers."""
    policy_id = _slug(request.policy_id or ctx.invocation_id)
    if not policy_id:
        raise _error("INVALID_POLICY_ID", "The policy ID cannot be converted to a valid slug.")
    with ctx.stage("decomposition") as stage:
        prediction = run_signature(
            lm,
            PolicyDecompositionSignature,
            stage=stage,
            policy_text=request.policy_text,
            construction_context=request.construction_context,
        )
        raw_rules = prediction.rules
        if not isinstance(raw_rules, list) or not raw_rules:
            raise _error("NO_NORMATIVE_RULES", "The policy contains no identified normative rules.")
        rules = [_rule(raw, request, policy_id) for raw in raw_rules]
        if len({rule["id"] for rule in rules}) != len(rules):
            raise _error("DUPLICATE_CONTROL_ID", "The decomposed rules have duplicate control IDs.")
        stage.output = {"control_ids": [rule["id"] for rule in rules]}
    return rules


def _tool_catalog(config: PolicyConfig, servers: Mapping[str, MCPServerConfig] | None) -> dict[str, list[str]]:
    if servers is None:
        return config.evidence_tools
    catalog: dict[str, list[str]] = {}
    for name, tools in config.evidence_tools.items():
        server = servers.get(name)
        if server is None:
            continue
        for tool in tools:
            try:
                check_launch_safeguards(server, tool)
            except EvidenceError:
                continue
            catalog.setdefault(name, []).append(tool)
    return catalog


def _catalog_entry(declaration: ParameterDeclaration) -> str:
    data = declaration.model_dump(mode="json")
    return canonical_json({key: data[key] for key in ("value_schema", "default", "construction_value") if key in data})


def _validate_evidence_bindings(
    evidence: list[EvidenceDraft],
    parameters: dict[str, ParameterDeclaration],
    tools: dict[str, list[str]],
    allowed_pairs: set[tuple[str, str]] | None = None,
) -> None:
    if not evidence or len({item.name for item in evidence}) != len(evidence):
        raise ValueError("Evidence names must be unique and nonempty.")
    for item in evidence:
        if item.tool not in tools.get(item.server, []):
            raise ValueError("Evidence tool is not authorized.")
        if allowed_pairs is not None and (item.server, item.tool) not in allowed_pairs:
            raise ValueError("Evidence tool was not selected for this rule.")
        for binding in item.arguments.values():
            if binding.parameter is not None and binding.parameter not in parameters:
                raise ValueError("Evidence references an undeclared parameter.")
            if binding.template is not None:
                for name in extract_argument_template_params(binding.template):
                    if name not in parameters:
                        raise ValueError(f"Evidence template references undeclared parameter '{name}'.")
                    if not has_safe_interpolation_constraint(parameters[name].value_schema):
                        raise ValueError(
                            f"Parameter '{name}' interpolated into template lacks a restrictive RE2 pattern."
                        )
    leaks = find_hardcoded_binding_literals(evidence, parameters)
    if leaks:
        ev_name, arg_name, param_name, val = leaks[0]
        raise ValueError(
            f"Evidence '{ev_name}' argument '{arg_name}' literal hardcodes construction_value '{val}' "
            f"of parameter '{param_name}'; use parameter or template binding instead."
        )


def _referenced_evidence_params(evidence: list[EvidenceDraft]) -> set[str]:
    names: set[str] = set()
    for item in evidence:
        for binding in item.arguments.values():
            if binding.parameter is not None:
                names.add(binding.parameter)
            elif binding.template is not None:
                names.update(extract_argument_template_params(binding.template))
    return names


def _parse_parameters(raw: Any, stage: str) -> dict[str, ParameterDeclaration]:
    if not isinstance(raw, dict):
        raise PolicyError(
            [ErrorDetail(code="INVALID_DECLARATION", stage=stage, message="Parameters must be a mapping.")], 1
        )
    try:
        return {name: ParameterDeclaration.model_validate(value) for name, value in raw.items()}
    except (ValidationError, ValueError, TypeError, EvidenceError) as exc:
        raise PolicyError(
            [ErrorDetail(code="INVALID_DECLARATION", stage=stage, message="Invalid parameter declaration.")], 1
        ) from exc


def _merge_catalog_additions(
    rule_id: str,
    catalog: dict[str, ParameterDeclaration],
    additions: dict[str, ParameterDeclaration],
    stage: str,
) -> dict[str, ParameterDeclaration]:
    merged = dict(catalog)
    for name, declaration in additions.items():
        if name in merged and _catalog_entry(merged[name]) != _catalog_entry(declaration):
            raise PolicyError(
                [
                    ErrorDetail(
                        code="PARAMETER_CONFLICT",
                        stage=stage,
                        control_id=rule_id,
                        parameter=name,
                        message=f"Conflicting declaration for '{name}'.",
                    )
                ],
                1,
            )
        merged.setdefault(name, declaration)
    return merged


def _validate_selected_tools(raw: Any, tools: dict[str, list[str]], rule_id: str) -> list[tuple[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise PolicyError(
            [
                ErrorDetail(
                    code="INVALID_DECLARATION",
                    stage="tool_selection",
                    control_id=rule_id,
                    message="At least one authorized tool must be selected.",
                )
            ],
            1,
        )
    pairs: list[tuple[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise PolicyError(
                [
                    ErrorDetail(
                        code="INVALID_DECLARATION",
                        stage="tool_selection",
                        control_id=rule_id,
                        message="Each selected tool must be a {server, tool} object.",
                    )
                ],
                1,
            )
        server, tool = item.get("server"), item.get("tool")
        if not isinstance(server, str) or not isinstance(tool, str) or tool not in tools.get(server, []):
            raise PolicyError(
                [
                    ErrorDetail(
                        code="INVALID_DECLARATION",
                        stage="tool_selection",
                        control_id=rule_id,
                        message="Selected tool is not authorized.",
                    )
                ],
                1,
            )
        pair = (server, tool)
        if pair not in pairs:
            pairs.append(pair)
    return pairs


def _bindings_from_prediction(
    prediction: Any,
    rule_id: str,
    catalog: dict[str, ParameterDeclaration],
    tools: dict[str, list[str]],
    allowed_pairs: set[tuple[str, str]] | None = None,
) -> tuple[dict[str, ParameterDeclaration], dict[str, ParameterDeclaration], list[EvidenceDraft]]:
    raw_new = getattr(prediction, "new_parameters", None)
    if raw_new is None:
        raw_new = {}
    new_params = _parse_parameters(raw_new, "evidence_bindings")
    merged = _merge_catalog_additions(rule_id, catalog, new_params, "evidence_bindings")
    try:
        evidence = [EvidenceDraft.model_validate(value) for value in prediction.evidence]
        _validate_evidence_bindings(evidence, merged, tools, allowed_pairs)
        return merged, new_params, evidence
    except (ValidationError, ValueError, AttributeError, TypeError, EvidenceError) as exc:
        raise PolicyError(
            [
                ErrorDetail(
                    code="INVALID_DECLARATION",
                    stage="evidence_bindings",
                    control_id=rule_id,
                    message="Invalid evidence binding declaration.",
                )
            ],
            1,
        ) from exc


def collect_preliminary_parameters(
    request: PolicyCreateRequest,
    ctx: InvocationContext,
    config: PolicyConfig,
    lm: Any,
    servers: Mapping[str, MCPServerConfig] | None = None,
) -> dict[str, ParameterDeclaration]:
    """Run one preliminary pass over the policy to seed the atomic parameter catalog."""
    tools = _tool_catalog(config, servers)
    with ctx.stage("policy_parameters") as stage:
        prediction = run_signature(
            lm,
            PolicyParametersSignature,
            stage=stage,
            policy_text=request.policy_text,
            construction_context=request.construction_context,
            tools=tools,
        )
        parameters = _parse_parameters(prediction.parameters, "policy_parameters")
        stage.output = {"parameter_names": list(parameters)}
    return parameters


def select_rule_tools(
    rule: dict[str, Any],
    tools: dict[str, list[str]],
    ctx: InvocationContext,
    lm: Any,
    feedback: str = "",
    retry: bool = False,
) -> list[tuple[str, str]]:
    """Select authorized MCP `(server, tool)` pairs for one rule."""
    meta: dict[str, Any] = {"control_id": rule["id"]}
    if retry:
        meta["retry"] = True
    with ctx.stage("tool_selection", meta) as stage:
        prediction = run_signature(
            lm,
            RuleToolSelectionSignature,
            stage=stage,
            rule={key: rule[key] for key in ("id", "description", "tags", "source") if key in rule},
            tools=tools,
            feedback=feedback,
        )
        pairs = _validate_selected_tools(prediction.selected_tools, tools, rule["id"])
        stage.output = {"selected_tools": [{"server": s, "tool": t} for s, t in pairs]}
    return pairs


def bind_rule_evidence(
    rule: dict[str, Any],
    request: PolicyCreateRequest,
    catalog: dict[str, ParameterDeclaration],
    selected_tools: list[tuple[str, str]],
    tool_metadata: dict[str, Any],
    tools: dict[str, list[str]],
    ctx: InvocationContext,
    lm: Any,
    feedback: str = "",
    retry: bool = False,
) -> tuple[dict[str, ParameterDeclaration], dict[str, ParameterDeclaration], list[EvidenceDraft]]:
    """Bind selected tool arguments to catalog parameters, literals, or safe templates."""
    meta: dict[str, Any] = {"control_id": rule["id"]}
    if retry:
        meta["retry"] = True
    rule_data = {key: rule[key] for key in ("id", "description", "tags", "source") if key in rule}
    with ctx.stage("evidence_bindings", meta) as stage:
        prediction = run_signature(
            lm,
            RuleEvidenceBindingsSignature,
            stage=stage,
            rule=rule_data,
            catalog={key: value.model_dump(mode="json") for key, value in catalog.items()},
            selected_tools=[{"server": s, "tool": t} for s, t in selected_tools],
            tool_metadata=_sanitize(tool_metadata),
            construction_context=request.construction_context,
            feedback=feedback,
        )
        merged, new_params, evidence = _bindings_from_prediction(
            prediction, rule["id"], catalog, tools, set(selected_tools)
        )
    return merged, new_params, evidence


def _missing_trials(
    rule_id: str,
    parameters: dict[str, ParameterDeclaration],
    required_names: set[str] | None = None,
) -> list[ErrorDetail]:
    targets = parameters if required_names is None else {k: v for k, v in parameters.items() if k in required_names}
    return [
        ErrorDetail(
            code="MISSING_CONSTRUCTION_CONTEXT",
            stage="evidence_bindings",
            control_id=rule_id,
            parameter=name,
            message=f"A trial value for parameter '{name}' is required.",
        )
        for name, declaration in targets.items()
        if declaration.required and not declaration.has_default and not declaration.has_construction_value
    ]


def _test_parameters(control: ControlDefinition, explicit: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, declaration in control.parameters.items():
        if name in explicit:
            result[name] = explicit[name]
        elif declaration.has_default:
            result[name] = declaration.default
        elif declaration.has_construction_value:
            result[name] = declaration.construction_value
        if name in result and validation_error(declaration.value_schema, result[name]) is not None:
            raise _test_failure(control, f"Invalid synthetic value for parameter '{name}'.")
        if name not in result and declaration.required:
            raise _test_failure(control, f"Missing synthetic value for parameter '{name}'.")
    return result


def _test_failure(control: ControlDefinition, message: str) -> PolicyError:
    return PolicyError(
        [ErrorDetail(code="SYNTHETIC_TEST_FAILED", stage="synthetic_test", control_id=control.id, message=message)], 1
    )


def validate_synthetic_tests(control: ControlDefinition, lm_provider: Callable[[], Any]) -> None:
    """Run mandatory embedded completeness, selection, and criterion tests."""
    try:
        _validate_completeness_tests(control)
        for case in control.test_cases.selection_tests:
            parameters = _test_parameters(control, case.parameters)
            selected = run_selection(control.selection, case.mock_evidence, parameters)
            _, errors = validate_subjects(selected)
            if errors or (case.expected_outcome == "NOT_APPLICABLE" and selected):
                raise _test_failure(control, "Synthetic selection test failed.")
            if case.expected_subjects is not None and selected != case.expected_subjects:
                raise _test_failure(control, "Synthetic selection test failed.")
        criterion = control.criterion
        program = compile_cel(criterion.expression) if isinstance(criterion, DeterministicCriterion) else None
        for criterion_case in control.test_cases.criterion_tests:
            result, errors = _evaluate_subject(
                control,
                criterion_case.subject,
                _test_parameters(control, criterion_case.parameters),
                program,
                lm_provider,
            )
            if errors or result.state != criterion_case.expected_state:
                raise _test_failure(control, "Synthetic criterion test failed.")
    except PolicyError:
        raise
    except Exception as exc:
        raise _test_failure(control, "Synthetic test could not be evaluated.") from exc


def _validate_completeness_tests(control: ControlDefinition) -> None:
    expressions = {item.name: item.complete_when for item in control.evidence}
    for case in control.test_cases.completeness_tests:
        context = case.context
        complete = evaluate_completeness(expressions[case.evidence], context.data, context.arguments, context.response)
        if (complete is True) != case.expected_complete:
            raise _test_failure(control, "Synthetic evidence completeness test failed.")


def _last_call_id(stage: Any) -> str | None:
    calls = getattr(stage, "llm_calls", None) or []
    return calls[-1].get("call_id") if calls else None


def _capture_snapshot(
    ctx: InvocationContext,
    control_id: str,
    samples: dict[str, EvidenceSample],
    parameters: dict[str, Any],
) -> None:
    if not ctx.capture_eval_dir:
        return
    root = Path(ctx.capture_eval_dir) / ctx.invocation_id
    root.mkdir(parents=True, exist_ok=True)
    payload = redact_secrets(
        {
            "invocation_id": ctx.invocation_id,
            "control_id": control_id,
            "parameters": parameters,
            "evidence": {name: sample.data for name, sample in samples.items()},
            "arguments": {name: sample.arguments for name, sample in samples.items()},
            "responses": {name: sample.response for name, sample in samples.items()},
            "tool_metadata": {name: _sanitize(sample.tool_metadata) for name, sample in samples.items()},
        }
    )
    (root / f"{control_id}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _author_error(code: str, stage: str, control_id: str, message: str) -> PolicyError:
    return PolicyError([ErrorDetail(code=code, stage=stage, control_id=control_id, message=message)], 1)


def _author_completeness(
    rule: dict[str, Any],
    parameters: dict[str, Any],
    evidence: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    tool_metadata: dict[str, Any],
    ctx: InvocationContext,
    lm: Any,
    max_retries: int,
    samples: dict[str, EvidenceSample] | None = None,
    trace_outputs: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[EvidenceDeclaration], list[Any]]:
    feedback = ""
    last_code, last_detail = "INVALID_CONTROL", "Generated evidence does not match its schema."
    with ctx.stage("completeness_authoring", {"control_id": rule["id"]}) as stage:
        for _attempt in range(max_retries + 1):
            completeness = run_signature(
                lm,
                EvidenceCompletenessSignature,
                stage=stage,
                rule=rule,
                parameters=parameters,
                evidence=evidence,
                observations=observations,
                tool_metadata=tool_metadata,
                feedback=feedback,
            )
            call_id = _last_call_id(stage)
            decls, err_code, err_detail = verify_completeness_attempt(
                rule["evidence_drafts"],
                completeness.evidence_checks,
                completeness.completeness_tests,
                samples,
                parameters=parameters,
            )
            if decls is not None:
                ctx.attach_call_validation(call_id, True)
                if samples is not None and trace_outputs is not None:
                    for item in decls:
                        trace_outputs[item.name][item.name] = sanitize_evidence(samples[item.name].data, item)
                return decls, list(completeness.completeness_tests)
            last_code = err_code or "INVALID_CONTROL"
            last_detail = err_detail or "Completeness verification failed."
            ctx.attach_call_validation(call_id, False, last_code, last_detail)
            record_llm_validation_error("EvidenceCompletenessSignature", last_code)
            feedback = f"Previous attempt failed [{last_code}]: {last_detail}"
    raise _author_error(last_code, "construction", rule["id"], last_detail)


def _author_selection(
    rule_data: dict[str, Any],
    parameters: dict[str, Any],
    param_decls: dict[str, ParameterDeclaration],
    evidence: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    tool_metadata: dict[str, Any],
    ctx: InvocationContext,
    lm: Any,
    max_retries: int,
    evidence_data: dict[str, Any] | None = None,
    trial_params: dict[str, Any] | None = None,
) -> tuple[str, list[Any], list[dict[str, Any]] | None]:
    feedback = ""
    last_code, last_detail = "INVALID_CONTROL", "Selection authoring failed."
    with ctx.stage("selection_authoring", {"control_id": rule_data["id"]}) as stage:
        for _attempt in range(max_retries + 1):
            selection = run_signature(
                lm,
                RuleSelectionSignature,
                stage=stage,
                rule=rule_data,
                parameters=parameters,
                evidence=evidence,
                observations=observations,
                tool_metadata=tool_metadata,
                feedback=feedback,
            )
            call_id = _last_call_id(stage)
            subjects, err_code, err_detail = verify_selection_attempt(
                selection.selection, selection.selection_tests, param_decls, evidence_data, trial_params
            )
            if subjects is not None:
                ctx.attach_call_validation(call_id, True)
                return (
                    selection.selection,
                    list(selection.selection_tests),
                    (subjects if evidence_data is not None else None),
                )
            last_code = err_code or "SYNTHETIC_TEST_FAILED"
            last_detail = err_detail or "Selection verification failed."
            ctx.attach_call_validation(call_id, False, last_code, last_detail)
            record_llm_validation_error("RuleSelectionSignature", last_code)
            feedback = f"Previous attempt failed [{last_code}]: {last_detail}"
    raise _author_error(last_code, "synthetic_test", rule_data["id"], last_detail)


def _author_criterion(
    rule: dict[str, Any],
    rule_data: dict[str, Any],
    parameters: dict[str, Any],
    final_evidence: list[EvidenceDeclaration],
    selection_expr: str,
    selection_tests: list[Any],
    completeness_tests: list[Any],
    ctx: InvocationContext,
    lm: Any,
    max_retries: int,
    live_subjects: list[dict[str, Any]] | None,
    trial_params: dict[str, Any],
) -> ControlDefinition:
    feedback = ""
    last_code, last_detail = "INVALID_CONTROL", "Generated control does not match its schema."
    with ctx.stage("criterion_authoring", {"control_id": rule_data["id"]}) as stage:
        for _attempt in range(max_retries + 1):
            criterion = run_signature(
                lm,
                RuleCriterionSignature,
                stage=stage,
                rule=rule_data,
                parameters=parameters,
                selection=selection_expr,
                selection_tests=selection_tests,
                feedback=feedback,
            )
            call_id = _last_call_id(stage)
            test_cases = {
                "selection_tests": selection_tests,
                "criterion_tests": criterion.criterion_tests,
                "completeness_tests": completeness_tests,
            }
            control, err_code, err_detail = verify_criterion_attempt(
                rule,
                final_evidence,
                selection_expr,
                criterion.criterion,
                test_cases,
                parameters,
                live_subjects,
                trial_params,
                lambda: lm,
            )
            if control is not None:
                ctx.attach_call_validation(call_id, True)
                return control
            last_code = err_code or "INVALID_CONTROL"
            last_detail = err_detail or "Criterion verification failed."
            ctx.attach_call_validation(call_id, False, last_code, last_detail)
            record_llm_validation_error("RuleCriterionSignature", last_code)
            feedback = f"Previous attempt failed [{last_code}]: {last_detail}"
    raise _author_error(last_code, "synthetic_test", rule_data["id"], last_detail)


def _build_control(
    rule: dict[str, Any],
    ctx: InvocationContext,
    lm: Any,
    observations: list[dict[str, Any]],
    samples: dict[str, EvidenceSample] | None = None,
    trace_outputs: dict[str, dict[str, Any]] | None = None,
    max_retries: int = 0,
    trial_params: dict[str, Any] | None = None,
) -> ControlDefinition:
    parameters = {name: value.model_dump(mode="json") for name, value in rule["parameters"].items()}
    evidence = [item.model_dump(mode="json") for item in rule["evidence"]]
    rule_data = {key: rule[key] for key in ("id", "description", "tags", "source")}
    tool_metadata = {name: _sanitize(sample.tool_metadata) for name, sample in (samples or {}).items()}
    final_evidence, comp_tests = _author_completeness(
        {**rule_data, "evidence_drafts": rule["evidence"]},
        parameters,
        evidence,
        observations,
        tool_metadata,
        ctx,
        lm,
        max_retries,
        samples,
        trace_outputs,
    )
    evidence_data = {name: sample.data for name, sample in samples.items()} if samples is not None else None
    resolved_trial = trial_params if trial_params is not None else _trial_parameters(rule)
    sel_expr, sel_tests, live_subjects = _author_selection(
        rule_data,
        parameters,
        rule["parameters"],
        evidence,
        observations,
        tool_metadata,
        ctx,
        lm,
        max_retries,
        evidence_data,
        resolved_trial,
    )
    return _author_criterion(
        rule,
        rule_data,
        parameters,
        final_evidence,
        sel_expr,
        sel_tests,
        comp_tests,
        ctx,
        lm,
        max_retries,
        live_subjects,
        resolved_trial,
    )


async def create_controls(
    request: PolicyCreateRequest,
    ctx: InvocationContext,
    config: PolicyConfig,
    collector_factory: Callable[[], Any],
    lm: Any,
    servers: Mapping[str, MCPServerConfig] | None = None,
) -> PolicyCreateResult:
    """Construct controls using preliminary parameters, per-rule binding, and pruning."""
    try:
        rules = decompose_policy(request, ctx, lm)
        tools = _tool_catalog(config, servers)
        catalog = collect_preliminary_parameters(request, ctx, config, lm, servers)
        attempts = config.trial_attempts if request.trial_attempts is None else request.trial_attempts
        if attempts:
            return await _create_with_trials(
                rules, catalog, tools, request, ctx, config, collector_factory, lm, attempts
            )
        controls: list[ControlDefinition] = []
        for rule in rules:
            selected_tools = select_rule_tools(rule, tools, ctx, lm)
            merged_catalog, _new_params, evidence = bind_rule_evidence(
                rule, request, catalog, selected_tools, {}, tools, ctx, lm
            )
            catalog = merged_catalog
            rule_with_bindings = {**rule, "parameters": catalog, "evidence": evidence}
            control = _build_control(rule_with_bindings, ctx, lm, [], max_retries=config.authoring_max_retries)
            controls.append(control)
        return PolicyCreateResult(invocation_id=ctx.invocation_id, controls=controls)
    except PolicyError as exc:
        return PolicyCreateResult(invocation_id=ctx.invocation_id, errors=exc.errors)
    except EvidenceError as exc:
        return PolicyCreateResult(
            invocation_id=ctx.invocation_id, errors=[ErrorDetail(code=exc.code, stage="evidence", message=exc.message)]
        )
    except Exception:
        return PolicyCreateResult(
            invocation_id=ctx.invocation_id,
            errors=[ErrorDetail(code="CREATION_FAILED", stage="construction", message="Control creation failed.")],
        )


async def _create_with_trials(
    rules: list[dict[str, Any]],
    catalog: dict[str, ParameterDeclaration],
    tools: dict[str, list[str]],
    request: PolicyCreateRequest,
    ctx: InvocationContext,
    config: PolicyConfig,
    collector_factory: Callable[[], Any],
    lm: Any,
    attempts: int,
) -> PolicyCreateResult:
    controls: list[ControlDefinition] = []
    working_catalog = dict(catalog)
    try:
        async with collector_factory() as collector:
            for rule in rules:
                control, working_catalog = await _construct_with_trial(
                    rule, request, working_catalog, tools, ctx, config, collector, lm, attempts
                )
                controls.append(control)
    except ServerUnavailableError as exc:
        return PolicyCreateResult(
            invocation_id=ctx.invocation_id,
            errors=[ErrorDetail(code="MCP_SERVER_UNAVAILABLE", stage="evidence", message=str(exc))],
        )
    return PolicyCreateResult(invocation_id=ctx.invocation_id, controls=controls)


def _trial_parameters(rule: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for name, declaration in rule["parameters"].items():
        if declaration.has_construction_value:
            values[name] = declaration.construction_value
        elif declaration.has_default:
            values[name] = declaration.default
    return values


def _discover(
    rule: dict[str, Any],
    evidence: dict[str, Any],
    parameters: dict[str, Any],
    ctx: InvocationContext,
    config: PolicyConfig,
    lm: Any,
) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    rule_data = {key: rule[key] for key in ("id", "description", "tags", "source")}
    for query_index in range(1, config.discovery_max_queries + 1):
        with ctx.stage("evidence_discovery", {"control_id": rule["id"], "query": query_index}) as stage:
            response = run_signature(
                lm,
                EvidenceDiscoverySignature,
                stage=stage,
                rule=rule_data,
                observations=observations,
                available_evidence=[
                    {"name": item.name, "server": item.server, "tool": item.tool} for item in rule["evidence"]
                ],
                available_parameters=list(parameters),
            )
            if response.done is True:
                break
            if not isinstance(response.query, str) or not response.query.strip():
                raise PolicyError(
                    [
                        ErrorDetail(
                            code="INVALID_DISCOVERY_QUERY",
                            stage="discovery",
                            control_id=rule["id"],
                            message="A discovery query is required.",
                        )
                    ],
                    1,
                )
            output = run_discovery_query(
                response.query,
                {"evidence": _sanitize(evidence), "parameters": parameters},
                config.discovery_max_output_bytes,
            )
            observations.append({"query": response.query, "result": output})
    return observations


def _run_trial(control: ControlDefinition, evidence: dict[str, Any], parameters: dict[str, Any], lm: Any) -> None:
    try:
        selected = run_selection(control.selection, evidence, parameters)
        subjects, errors = validate_subjects(selected)
        if errors:
            raise _test_failure(control, "Live selection returned invalid subjects.")
        if not subjects:
            control.creation_check = control.creation_check.model_copy(
                update={"trial": "passed", "outcome": "NOT_APPLICABLE"}
            )
            return
        criterion = control.criterion
        program = compile_cel(criterion.expression) if isinstance(criterion, DeterministicCriterion) else None
        for subject in subjects:
            _, errors = _evaluate_subject(control, subject, parameters, program, lambda: lm)
            if errors:
                raise _test_failure(control, "Live criterion evaluation failed.")
        control.creation_check = control.creation_check.model_copy(
            update={"trial": "passed", "criterion_executed": True}
        )
    except ExpressionError as exc:
        raise _test_failure(control, "Live trial expression failed.") from exc


async def _construct_with_trial(
    rule: dict[str, Any],
    request: PolicyCreateRequest,
    catalog: dict[str, ParameterDeclaration],
    tools: dict[str, list[str]],
    ctx: InvocationContext,
    config: PolicyConfig,
    collector: EvidenceCollector,
    lm: Any,
    attempts: int,
) -> tuple[ControlDefinition, dict[str, ParameterDeclaration]]:
    last_error: PolicyError | None = None
    recorded: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for attempt in range(attempts):
        try:
            feedback = str(last_error) if attempt and last_error is not None else ""
            selected_tools = select_rule_tools(rule, tools, ctx, lm, feedback=feedback, retry=bool(attempt))
            tool_metadata = await collector.inspect_tools(selected_tools)
            merged_catalog, _new_params, evidence = bind_rule_evidence(
                rule,
                request,
                catalog,
                selected_tools,
                tool_metadata,
                tools,
                ctx,
                lm,
                feedback=feedback,
                retry=bool(attempt),
            )
            missing = _missing_trials(rule["id"], merged_catalog, _referenced_evidence_params(evidence))
            if missing:
                raise PolicyError(missing, 1)
            rule_with_bindings = {**rule, "parameters": merged_catalog, "evidence": evidence}
            parameters = _trial_parameters(rule_with_bindings)
            samples, trace_outputs = await _discovery_samples(rule_with_bindings, parameters, ctx, collector, recorded)
            _capture_snapshot(ctx, rule["id"], samples, parameters)
            evidence_data = {name: sample.data for name, sample in samples.items()}
            observations = _discover(rule_with_bindings, evidence_data, parameters, ctx, config, lm)
            control = _build_control(
                rule_with_bindings,
                ctx,
                lm,
                observations,
                samples,
                trace_outputs,
                max_retries=config.authoring_max_retries,
                trial_params=parameters,
            )
            record_creation_attempt("ok", attempt + 1)
            return control, merged_catalog
        except PolicyError as exc:
            last_error = exc
        except EvidenceError as exc:
            last_error = PolicyError(
                [ErrorDetail(code=exc.code, stage="evidence", control_id=rule["id"], message=exc.message)], 1
            )
    record_creation_attempt("error", attempts)
    assert last_error is not None
    raise last_error


async def _discovery_samples(
    rule: dict[str, Any],
    parameters: dict[str, Any],
    ctx: InvocationContext,
    collector: EvidenceCollector,
    recorded: dict[tuple[str, str, str, str], dict[str, Any]],
) -> tuple[dict[str, EvidenceSample], dict[str, dict[str, Any]]]:
    samples: dict[str, EvidenceSample] = {}
    trace_outputs: dict[str, dict[str, Any]] = {}
    with ctx.stage("evidence", {"control_id": rule["id"]}) as stage:
        output: dict[str, Any] = {}
        stage.output = output
        for item in rule["evidence"]:
            sample = await collector.sample(item, parameters)
            key = (item.name, item.server, item.tool, canonical_json(sample.arguments))
            if key not in recorded:
                output[item.name] = sanitize_evidence(sample.data)
                recorded[key] = output
            trace_outputs[item.name] = recorded[key]
            samples[item.name] = sample
    return samples, trace_outputs
