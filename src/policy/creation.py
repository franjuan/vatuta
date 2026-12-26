"""Construct controls from policy text in validated authoring stages."""

import json
import re
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from src.mcp.config import MCPContainerConfig
from src.metrics.policy_metrics import record_creation_attempt, record_llm_validation_error
from src.policy.config import PolicyConfig
from src.policy.evidence import EvidenceCollector, require_complete
from src.policy.evidence_error import EvidenceError
from src.policy.evidence_sample import EvidenceSample
from src.policy.execution import _evaluate_subject
from src.policy.expression_error import ExpressionError
from src.policy.expressions import compile_cel, evaluate_completeness, run_discovery_query, run_selection
from src.policy.invocation_context import InvocationContext
from src.policy.json_schema import canonical_json, validation_error
from src.policy.launch_safeguards import check_launch_safeguards
from src.policy.llm_runner import run_signature
from src.policy.models.control_definition import ControlDefinition
from src.policy.models.deterministic_criterion import DeterministicCriterion
from src.policy.models.error_detail import ErrorDetail
from src.policy.models.evidence_declaration import EvidenceDeclaration
from src.policy.models.evidence_draft import EvidenceDraft
from src.policy.models.parameter_declaration import ParameterDeclaration
from src.policy.models.policy_create_request import PolicyCreateRequest
from src.policy.models.policy_create_result import PolicyCreateResult
from src.policy.policy_error import PolicyError
from src.policy.semantic import _sanitize
from src.policy.server_unavailable_error import ServerUnavailableError
from src.policy.signatures.evidence_completeness import EvidenceCompletenessSignature
from src.policy.signatures.evidence_discovery import EvidenceDiscoverySignature
from src.policy.signatures.policy_decomposition import PolicyDecompositionSignature
from src.policy.signatures.rule_criterion import RuleCriterionSignature
from src.policy.signatures.rule_evidence_and_parameters import RuleEvidenceAndParametersSignature
from src.policy.signatures.rule_selection import RuleSelectionSignature
from src.policy.subjects import validate_subjects
from src.policy.trace import redact_secrets, sanitize_evidence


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


def _declarations(
    prediction: Any, tools: dict[str, list[str]]
) -> tuple[dict[str, ParameterDeclaration], list[EvidenceDraft]]:
    try:
        parameters = {name: ParameterDeclaration.model_validate(value) for name, value in prediction.parameters.items()}
        evidence = [EvidenceDraft.model_validate(value) for value in prediction.evidence]
        if not evidence or len({item.name for item in evidence}) != len(evidence):
            raise ValueError("Evidence names must be unique and nonempty.")
        for item in evidence:
            if item.tool not in tools.get(item.server, []):
                raise ValueError("Evidence tool is not authorized.")
            if any(
                binding.parameter not in parameters
                for binding in item.arguments.values()
                if binding.parameter is not None
            ):
                raise ValueError("Evidence references an undeclared parameter.")
        return parameters, evidence
    except (ValidationError, ValueError, AttributeError, TypeError, EvidenceError) as exc:
        raise PolicyError(
            [
                ErrorDetail(
                    code="INVALID_DECLARATION", stage="parameters", message="Invalid parameter or evidence declaration."
                )
            ],
            1,
        ) from exc


def _tool_catalog(config: PolicyConfig, servers: dict[str, MCPContainerConfig] | None) -> dict[str, list[str]]:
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


def _missing_trials(rule_id: str, parameters: dict[str, ParameterDeclaration]) -> list[ErrorDetail]:
    return [
        ErrorDetail(
            code="MISSING_CONSTRUCTION_CONTEXT",
            stage="parameters",
            control_id=rule_id,
            parameter=name,
            message=f"A trial value for parameter '{name}' is required.",
        )
        for name, declaration in parameters.items()
        if declaration.required and not declaration.has_default and not declaration.has_construction_value
    ]


def collect_declarations(
    rules: list[dict[str, Any]],
    request: PolicyCreateRequest,
    ctx: InvocationContext,
    config: PolicyConfig,
    lm: Any,
    servers: dict[str, MCPContainerConfig] | None = None,
) -> list[dict[str, Any]]:
    """Collect immutable shared parameters and evidence declarations before starting MCP."""
    catalog: dict[str, ParameterDeclaration] = {}
    errors: list[ErrorDetail] = []
    declared: list[dict[str, Any]] = []
    attempts = config.trial_attempts if request.trial_attempts is None else request.trial_attempts
    tools = _tool_catalog(config, servers)
    for rule in rules:
        with ctx.stage("parameters", {"control_id": rule["id"]}) as stage:
            prediction = run_signature(
                lm,
                RuleEvidenceAndParametersSignature,
                stage=stage,
                rule=rule,
                catalog={key: value.model_dump(mode="json") for key, value in catalog.items()},
                tools=tools,
                tool_metadata={},
                construction_context=request.construction_context,
                feedback="",
            )
            parameters, evidence = _declarations(prediction, tools)
            for name, parameter in parameters.items():
                if name in catalog and _catalog_entry(catalog[name]) != _catalog_entry(parameter):
                    raise PolicyError(
                        [
                            ErrorDetail(
                                code="PARAMETER_CONFLICT",
                                stage="parameters",
                                control_id=rule["id"],
                                parameter=name,
                                message=f"Conflicting declaration for '{name}'.",
                            )
                        ],
                        1,
                    )
                catalog.setdefault(name, parameter)
            if attempts > 0:
                errors.extend(_missing_trials(rule["id"], parameters))
            declared.append({**rule, "parameters": parameters, "evidence": evidence})
    if errors:
        raise PolicyError(errors, 1)
    return declared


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


def _final_evidence(drafts: list[EvidenceDraft], checks: dict[str, Any]) -> list[EvidenceDeclaration]:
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


def _build_control(
    rule: dict[str, Any],
    ctx: InvocationContext,
    lm: Any,
    observations: list[dict[str, Any]],
    samples: dict[str, EvidenceSample] | None = None,
    trace_outputs: dict[str, dict[str, Any]] | None = None,
) -> ControlDefinition:
    parameters = {name: value.model_dump(mode="json") for name, value in rule["parameters"].items()}
    evidence = [item.model_dump(mode="json") for item in rule["evidence"]]
    rule_data = {key: rule[key] for key in ("id", "description", "tags", "source")}
    tool_metadata = {name: _sanitize(sample.tool_metadata) for name, sample in (samples or {}).items()}
    with ctx.stage("completeness_authoring", {"control_id": rule["id"]}) as stage:
        completeness = run_signature(
            lm,
            EvidenceCompletenessSignature,
            stage=stage,
            rule=rule_data,
            parameters=parameters,
            evidence=evidence,
            observations=observations,
            tool_metadata=tool_metadata,
        )
        comp_call = _last_call_id(stage)
        try:
            final_evidence = _final_evidence(rule["evidence"], completeness.evidence_checks)
        except (ValidationError, ValueError, AttributeError) as exc:
            ctx.attach_call_validation(comp_call, False, "INVALID_CONTROL", "Generated evidence schema invalid.")
            record_llm_validation_error("EvidenceCompletenessSignature", "INVALID_CONTROL")
            raise PolicyError(
                [
                    ErrorDetail(
                        code="INVALID_CONTROL",
                        stage="construction",
                        control_id=rule["id"],
                        message="Generated evidence does not match its schema.",
                    )
                ],
                1,
            ) from exc
        if samples is not None and trace_outputs is not None:
            for item in final_evidence:
                trace_outputs[item.name][item.name] = sanitize_evidence(samples[item.name].data, item)
    with ctx.stage("selection_authoring", {"control_id": rule["id"]}) as stage:
        selection = run_signature(
            lm,
            RuleSelectionSignature,
            stage=stage,
            rule=rule_data,
            parameters=parameters,
            evidence=evidence,
            observations=observations,
            tool_metadata=tool_metadata,
        )
        sel_call = _last_call_id(stage)
    with ctx.stage("criterion_authoring", {"control_id": rule["id"]}) as stage:
        criterion = run_signature(
            lm,
            RuleCriterionSignature,
            stage=stage,
            rule=rule_data,
            parameters=parameters,
            selection=selection.selection,
            selection_tests=selection.selection_tests,
        )
        crit_call = _last_call_id(stage)
    try:
        control = ControlDefinition.model_validate(
            {
                **rule,
                "parameters": parameters,
                "evidence": [item.model_dump(mode="json") for item in final_evidence],
                "selection": selection.selection,
                "criterion": criterion.criterion,
                "test_cases": {
                    "selection_tests": selection.selection_tests,
                    "criterion_tests": criterion.criterion_tests,
                    "completeness_tests": completeness.completeness_tests,
                },
                "creation_check": {"trial": "skipped", "criterion_executed": False},
            }
        )
        for call_id in (comp_call, sel_call, crit_call):
            ctx.attach_call_validation(call_id, True)
        return control
    except ValidationError as exc:
        ctx.attach_call_validation(crit_call, False, "INVALID_CONTROL", "Control schema validation failed.")
        record_llm_validation_error("RuleCriterionSignature", "INVALID_CONTROL")
        raise PolicyError(
            [
                ErrorDetail(
                    code="INVALID_CONTROL",
                    stage="construction",
                    control_id=rule["id"],
                    message="Generated control does not match its schema.",
                )
            ],
            1,
        ) from exc


async def create_controls(
    request: PolicyCreateRequest,
    ctx: InvocationContext,
    config: PolicyConfig,
    collector_factory: Callable[[], Any],
    lm: Any,
    servers: dict[str, MCPContainerConfig] | None = None,
) -> PolicyCreateResult:
    """Construct controls and return all controls only when every validation succeeds."""
    try:
        rules = decompose_policy(request, ctx, lm)
        rules = collect_declarations(rules, request, ctx, config, lm, servers)
        attempts = config.trial_attempts if request.trial_attempts is None else request.trial_attempts
        if attempts:
            return await _create_with_trials(rules, request, ctx, config, collector_factory, lm, attempts, servers)
        controls = [_build_control(rule, ctx, lm, []) for rule in rules]
        for control in controls:
            validate_synthetic_tests(control, lambda: lm)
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
    request: PolicyCreateRequest,
    ctx: InvocationContext,
    config: PolicyConfig,
    collector_factory: Callable[[], Any],
    lm: Any,
    attempts: int,
    servers: dict[str, MCPContainerConfig] | None,
) -> PolicyCreateResult:
    controls: list[ControlDefinition] = []
    catalog = {name: declaration for rule in rules for name, declaration in rule["parameters"].items()}
    try:
        async with collector_factory() as collector:
            for rule in rules:
                control = await _construct_with_trial(
                    rule, request, catalog, ctx, config, collector, lm, attempts, servers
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
    ctx: InvocationContext,
    config: PolicyConfig,
    collector: EvidenceCollector,
    lm: Any,
    attempts: int,
    servers: dict[str, MCPContainerConfig] | None,
) -> ControlDefinition:
    last_error: PolicyError | None = None
    recorded: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for attempt in range(attempts):
        try:
            if attempt:
                assert last_error is not None
                metadata = collector.known_metadata(rule["evidence"])
                rule = _retry_declarations(rule, request, catalog, ctx, config, lm, last_error, servers, metadata)
            parameters = _trial_parameters(rule)
            samples, trace_outputs = await _discovery_samples(rule, parameters, ctx, collector, recorded)
            _capture_snapshot(ctx, rule["id"], samples, parameters)
            evidence = {name: sample.data for name, sample in samples.items()}
            observations = _discover(rule, evidence, parameters, ctx, config, lm)
            control = _build_control(rule, ctx, lm, observations, samples, trace_outputs)
            validate_synthetic_tests(control, lambda: lm)
            for item in control.evidence:
                require_complete(item, samples[item.name])
            _run_trial(control, evidence, parameters, lm)
            record_creation_attempt("ok", attempt + 1)
            return control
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


def _retry_declarations(
    rule: dict[str, Any],
    request: PolicyCreateRequest,
    catalog: dict[str, ParameterDeclaration],
    ctx: InvocationContext,
    config: PolicyConfig,
    lm: Any,
    failure: PolicyError,
    servers: dict[str, MCPContainerConfig] | None,
    tool_metadata: dict[str, Any],
) -> dict[str, Any]:
    rule_data = {key: rule[key] for key in ("id", "description", "tags", "source")}
    tools = _tool_catalog(config, servers)
    with ctx.stage("parameters", {"control_id": rule["id"], "retry": True}) as stage:
        prediction = run_signature(
            lm,
            RuleEvidenceAndParametersSignature,
            stage=stage,
            rule=rule_data,
            catalog={key: value.model_dump(mode="json") for key, value in catalog.items()},
            tools=tools,
            tool_metadata=_sanitize(tool_metadata),
            construction_context=request.construction_context,
            feedback=str(failure),
        )
        parameters, evidence = _declarations(prediction, tools)
        for name, declaration in parameters.items():
            if name in catalog and _catalog_entry(catalog[name]) != _catalog_entry(declaration):
                raise PolicyError(
                    [
                        ErrorDetail(
                            code="PARAMETER_CONFLICT",
                            stage="parameters",
                            control_id=rule["id"],
                            parameter=name,
                            message=f"Conflicting declaration for '{name}'.",
                        )
                    ],
                    1,
                )
            catalog.setdefault(name, declaration)
        missing = _missing_trials(rule["id"], parameters)
        if missing:
            raise PolicyError(missing, 1)
        return {**rule_data, "parameters": parameters, "evidence": evidence}
