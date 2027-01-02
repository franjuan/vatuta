"""Execute inline policy controls using shared evidence and evaluators."""

import logging
import time
from typing import Any, Callable

from vatuta.metrics.policy_metrics import record_control
from vatuta.policy.evidence import EvidenceCollector
from vatuta.policy.evidence_error import EvidenceError
from vatuta.policy.expression_error import ExpressionError
from vatuta.policy.expressions import compile_cel, evaluate_cel, render_violation_message, run_selection
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.models.control_definition import ControlDefinition
from vatuta.policy.models.control_result import ControlResult
from vatuta.policy.models.deterministic_criterion import DeterministicCriterion
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_execute_request import PolicyExecuteRequest
from vatuta.policy.models.policy_execute_result import PolicyExecuteResult
from vatuta.policy.models.subject_result import SubjectResult
from vatuta.policy.models.trace_stage import TraceStage
from vatuta.policy.parameters import resolve_parameters
from vatuta.policy.policy_error import PolicyError
from vatuta.policy.semantic import evaluate_semantic, validate_semantic_projection
from vatuta.policy.server_unavailable_error import ServerUnavailableError
from vatuta.policy.subjects import validate_subjects
from vatuta.policy.trace import sanitize_evidence

logger = logging.getLogger(__name__)


def _preflight(request: PolicyExecuteRequest) -> tuple[dict[str, dict[str, Any]], list[ErrorDetail]]:
    ids = [control.id for control in request.controls]
    if not ids:
        return {}, [ErrorDetail(code="INVALID_REQUEST", stage="input", message="At least one control is required.")]
    if len(ids) != len(set(ids)):
        return {}, [ErrorDetail(code="DUPLICATE_CONTROL_ID", stage="input", message="Control IDs must be unique.")]
    return resolve_parameters(request.controls, request.parameters)


async def execute_controls(
    request: PolicyExecuteRequest,
    ctx: InvocationContext,
    collector: EvidenceCollector,
    lm_provider: Callable[[], Any],
) -> PolicyExecuteResult:
    """Execute validated inline controls, preserving completed results on server outages."""
    with ctx.stage(
        "input", {"control_ids": [control.id for control in request.controls], "parameters": request.parameters}
    ) as stage:
        values, errors = _preflight(request)
        stage.errors = [error.model_dump(mode="json") for error in errors]
    results: list[ControlResult] = []
    if errors:
        return PolicyExecuteResult(invocation_id=ctx.invocation_id, results=results, errors=errors)
    for control in request.controls:
        started = time.perf_counter()
        logger.info("Policy execution started for control %s", control.id)
        try:
            result = await _execute_one(control, values[control.id], collector, lm_provider, request.result_filter, ctx)
        except ServerUnavailableError as exc:
            errors.append(ErrorDetail(code="MCP_SERVER_UNAVAILABLE", stage="evidence", message=str(exc)))
            record_control(control.id, "ERROR", time.perf_counter() - started, ["MCP_SERVER_UNAVAILABLE"])
            logger.warning("Policy evidence unavailable for control %s", control.id)
            break
        results.append(result)
        logger.info(
            "Policy execution finished for control %s with status %s", control.id, result.outcome or "COMPLETED"
        )
        record_control(
            control.id,
            result.outcome or "COMPLETED",
            time.perf_counter() - started,
            [error.code for error in result.errors],
        )
    return PolicyExecuteResult(invocation_id=ctx.invocation_id, results=results, errors=errors)


async def _execute_one(
    control: ControlDefinition,
    parameters: dict[str, Any],
    collector: EvidenceCollector,
    lm_provider: Callable[[], Any],
    result_filter: str,
    ctx: InvocationContext,
) -> ControlResult:
    result = ControlResult(
        control_id=control.id, source=control.source, parameters=parameters, evaluation_mode=control.criterion.mode
    )
    try:
        with ctx.stage("evidence", {"control_id": control.id}) as stage:
            evidence = {item.name: await collector.acquire(item, parameters) for item in control.evidence}
            stage.output = {item.name: sanitize_evidence(evidence[item.name], item) for item in control.evidence}
        with ctx.stage("selection", {"control_id": control.id}) as stage:
            selected = run_selection(control.selection, evidence, parameters)
            stage.output = {"subject_count": len(selected)}
        if not selected:
            result.outcome = "NOT_APPLICABLE"
            return result
        subjects, result.errors = validate_subjects(selected)
        with ctx.stage("criterion", {"control_id": control.id}) as stage:
            evaluations = []
            try:
                program = (
                    compile_cel(control.criterion.expression)
                    if isinstance(control.criterion, DeterministicCriterion)
                    else None
                )
            except ExpressionError:
                for subject in subjects:
                    result.errors.append(
                        ErrorDetail(
                            code="CRITERION_ERROR",
                            stage="criterion",
                            message="Criterion could not be compiled.",
                            control_id=control.id,
                            subject_id=subject["id"],
                        )
                    )
                    if result_filter == "all":
                        result.subjects.append(
                            SubjectResult(id=subject["id"], descriptive_id=subject["descriptive_id"], state="ERROR")
                        )
                result.outcome = "ERROR"
                stage.errors = [error.model_dump(mode="json") for error in result.errors]
                return result
            for subject in subjects:
                verdict, errors = _evaluate_subject(control, subject, parameters, program, lm_provider, stage)
                result.errors.extend(errors)
                evaluations.append(verdict.model_dump(mode="json"))
                if result_filter == "all" or verdict.state == "NON_COMPLIANT":
                    result.subjects.append(verdict)
            stage.output = {"subject_count": len(subjects), "results": evaluations, "error_count": len(result.errors)}
            stage.errors = [error.model_dump(mode="json") for error in result.errors]
    except EvidenceError as exc:
        result.errors.append(ErrorDetail(code=exc.code, stage="evidence", message=exc.message, control_id=control.id))
    except ExpressionError:
        result.errors.append(
            ErrorDetail(code="SELECTION_ERROR", stage="selection", message="Selection failed.", control_id=control.id)
        )
    if result.errors:
        result.outcome = "ERROR"
    return result


def _evaluate_subject(
    control: ControlDefinition,
    subject: dict[str, Any],
    parameters: dict[str, Any],
    program: Any,
    lm_provider: Callable[[], Any],
    stage: TraceStage | None = None,
) -> tuple[SubjectResult, list[ErrorDetail]]:
    try:
        criterion = control.criterion
        if isinstance(criterion, DeterministicCriterion):
            passed = evaluate_cel(program, subject, parameters)
        else:
            validate_semantic_projection(criterion, subject)
            passed = evaluate_semantic(criterion, subject, parameters, lm_provider(), stage)
        if passed:
            return SubjectResult(id=subject["id"], descriptive_id=subject["descriptive_id"], state="COMPLIANT"), []
        try:
            message = render_violation_message(criterion.violation_message, subject, parameters)
        except ExpressionError as exc:
            raise PolicyError(
                [
                    ErrorDetail(
                        code="VIOLATION_MESSAGE_RENDER_ERROR",
                        stage="criterion",
                        message=str(exc),
                        subject_id=subject["id"],
                        control_id=control.id,
                    )
                ]
            ) from exc
        return (
            SubjectResult(
                id=subject["id"],
                descriptive_id=subject["descriptive_id"],
                state="NON_COMPLIANT",
                violation_message=message,
            ),
            [],
        )
    except (ExpressionError, PolicyError) as exc:
        errors = (
            exc.errors
            if isinstance(exc, PolicyError)
            else [
                ErrorDetail(
                    code="CRITERION_ERROR",
                    stage="criterion",
                    message="Criterion evaluation failed.",
                    subject_id=subject["id"],
                    control_id=control.id,
                )
            ]
        )
        return SubjectResult(id=subject["id"], descriptive_id=subject["descriptive_id"], state="ERROR"), errors
    except Exception:
        error = ErrorDetail(
            code="CRITERION_ERROR",
            stage="criterion",
            message="Criterion evaluation failed.",
            subject_id=subject["id"],
            control_id=control.id,
        )
        return SubjectResult(id=subject["id"], descriptive_id=subject["descriptive_id"], state="ERROR"), [error]
