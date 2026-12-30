"""Guided selection and parameter extraction for policy checks."""

import json
from pathlib import Path
from typing import Any, Awaitable, Callable

from vatuta.metrics.policy_metrics import record_llm_validation_error
from vatuta.policy.config import PolicyConfig
from vatuta.policy.files import query_controls
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.llm_runner import run_signature
from vatuta.policy.models.client_control_query import ClientControlQuery
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_execute_request import PolicyExecuteRequest
from vatuta.policy.models.policy_execute_result import PolicyExecuteResult
from vatuta.policy.parameters import resolve_parameters
from vatuta.policy.policy_error import PolicyError
from vatuta.policy.signatures.policy_check_parameter_extraction import PolicyCheckParameterExtractionSignature
from vatuta.policy.signatures.policy_check_rule_selection import PolicyCheckRuleSelectionSignature

Execute = Callable[[PolicyExecuteRequest, InvocationContext], Awaitable[PolicyExecuteResult]]
_PROJECTION = ["id", "description", "tags", "source"]


def _failure(code: str, message: str) -> PolicyError:
    return PolicyError([ErrorDetail(code=code, stage="check_rule_selection", message=message)], 1)


def _bounded_rows(rows: list[dict[str, Any]], limit: int, errors: list[str]) -> list[dict[str, Any]]:
    shown: list[dict[str, Any]] = []
    for row in rows:
        proposed = [*shown, row]
        observation = {"controls": proposed, "errors": errors}
        if len(json.dumps(observation, ensure_ascii=False).encode("utf-8")) > limit:
            break
        shown.append(row)
    return shown


def _is_valid_pair(pair: Any, seen: set[tuple[str, str]]) -> bool:
    if not isinstance(pair, dict) or set(pair) != {"file", "id"}:
        return False
    file_val, id_val = pair.get("file"), pair.get("id")
    return isinstance(file_val, str) and isinstance(id_val, str) and (file_val, id_val) in seen


def _reject_selection(ctx: InvocationContext, call_id: str | None, code: str, message: str) -> PolicyError:
    ctx.attach_call_validation(call_id, False, code)
    record_llm_validation_error("PolicyCheckRuleSelectionSignature", code)
    return _failure(code, message)


def _validate_chosen_controls(
    chosen: Any, seen: set[tuple[str, str]], ctx: InvocationContext, call_id: str | None
) -> list[dict[str, str]]:
    if not isinstance(chosen, list):
        raise _reject_selection(ctx, call_id, "INVALID_CONTROL_SELECTION", "Invalid selected control pairs.")
    if not chosen:
        raise _reject_selection(ctx, call_id, "NO_CONTROLS_MATCHED", "No controls were selected.")
    if any(not _is_valid_pair(pair, seen) for pair in chosen):
        raise _reject_selection(ctx, call_id, "INVALID_CONTROL_SELECTION", "A selected control was not shown.")
    ctx.attach_call_validation(call_id, True)
    return chosen


def _build_selection_query(raw_query: Any, allowed: set[tuple[str, str]] | None) -> ClientControlQuery:
    try:
        filters = dict(raw_query)
        filters.update(projection=_PROJECTION, include_merged_parameters=False)
        if allowed is not None:
            scoped_files = {file for file, _ in allowed}
            requested_files = filters.get("files")
            if requested_files is not None:
                scoped_files &= set(requested_files)
            filters["files"] = sorted(scoped_files)
        return ClientControlQuery.model_validate(filters)
    except (ValueError, TypeError):
        raise _failure("INVALID_CONTROL_SELECTION", "Invalid control selection query.") from None


def _record_observation(
    result: Any,
    config: PolicyConfig,
    allowed: set[tuple[str, str]] | None,
    seen: set[tuple[str, str]],
    observations: list[dict[str, Any]],
) -> None:
    candidates = [row for row in result.controls if allowed is None or (row["file"], row["id"]) in allowed]
    error_codes = [error.code for error in result.errors]
    rows = _bounded_rows(candidates, config.check_max_output_bytes, error_codes)
    seen.update((row["file"], row["id"]) for row in rows)
    observation = {"controls": rows, "errors": error_codes}
    if len(json.dumps(observation, ensure_ascii=False).encode("utf-8")) <= config.check_max_output_bytes:
        observations.append(observation)
    elif config.check_max_output_bytes >= 2:
        observations.append({})


def _choose(
    prompt: str,
    root: Path,
    config: PolicyConfig,
    ctx: InvocationContext,
    lm: Any,
    allowed: set[tuple[str, str]] | None,
) -> list[dict[str, str]]:
    observations: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for step in range(config.check_max_filter_queries + 1):
        with ctx.stage("check_rule_selection") as stage:
            response = run_signature(
                lm, PolicyCheckRuleSelectionSignature, stage=stage, prompt=prompt, observations=observations
            )
            call_id = stage.llm_calls[-1].get("call_id") if stage.llm_calls else None
        if response.done is True:
            return _validate_chosen_controls(response.selected_controls, seen, ctx, call_id)
        if step == config.check_max_filter_queries:
            raise _failure("CONTROL_SELECTION_INCOMPLETE", "Control selection was not confirmed.")
        query = _build_selection_query(response.query, allowed)
        with ctx.stage("check_control_query", query.model_dump(mode="json")) as stage:
            result = query_controls(root, query)
            stage.output = result.model_dump(mode="json", exclude_unset=True)
            stage.errors = [error.model_dump(mode="json") for error in result.errors]
        _record_observation(result, config, allowed, seen, observations)
    raise _failure("CONTROL_SELECTION_INCOMPLETE", "Control selection was not confirmed.")


def _reload(root: Path, selected: list[dict[str, str]]) -> Any:
    files = [pair["file"] for pair in selected]
    result = query_controls(root, ClientControlQuery(files=files, projection=["full"]))
    if result.errors:
        raise PolicyError(result.errors, 2)
    actual = {(item["file"], item["id"]) for item in result.controls}
    if actual != {(item["file"], item["id"]) for item in selected}:
        raise _failure("INVALID_CONTROL_SELECTION", "A selected control changed since it was shown.")
    return result


def _resolve_scope(root: Path, scope: ClientControlQuery | None) -> set[tuple[str, str]] | None:
    if scope is None:
        return None
    scoped = query_controls(
        root, scope.model_copy(update={"projection": _PROJECTION, "include_merged_parameters": False})
    )
    if scoped.errors:
        raise PolicyError(scoped.errors, 2)
    return {(row["file"], row["id"]) for row in scoped.controls}


def _extract_parameters(
    prompt: str, merged: list[Any], ctx: InvocationContext, lm: Any
) -> tuple[dict[str, Any], str | None]:
    if not merged:
        return {}, None
    with ctx.stage("check_parameter_extraction") as stage:
        response = run_signature(
            lm,
            PolicyCheckParameterExtractionSignature,
            stage=stage,
            prompt=prompt,
            parameters=[entry.model_dump(mode="json") for entry in merged],
        )
        call_id = stage.llm_calls[-1].get("call_id") if stage.llm_calls else None
        extracted = response.get("values")
        if isinstance(extracted, dict):
            return extracted, call_id
        ctx.attach_call_validation(call_id, False, "INVALID_REQUEST")
        record_llm_validation_error("PolicyCheckParameterExtractionSignature", "INVALID_REQUEST")
        err = ErrorDetail(
            code="INVALID_REQUEST",
            stage="check_parameter_extraction",
            message="Invalid extracted parameters.",
        )
        raise PolicyError([err], 2)


def _validate_extracted_parameters(
    request: PolicyExecuteRequest, ctx: InvocationContext, ext_call_id: str | None
) -> None:
    with ctx.stage("parameters") as stage:
        _, parameter_errors = resolve_parameters(request.controls, request.parameters)
        stage.errors = [error.model_dump(mode="json") for error in parameter_errors]
    if parameter_errors:
        code = parameter_errors[0].code
        ctx.attach_call_validation(ext_call_id, False, code)
        record_llm_validation_error("PolicyCheckParameterExtractionSignature", code)
        raise PolicyError(parameter_errors, 2)
    ctx.attach_call_validation(ext_call_id, True)


async def guided_check(
    prompt: str,
    root: Path,
    config: PolicyConfig,
    ctx: InvocationContext,
    lm: Any,
    execute: Execute,
    result_filter: str = "violations",
    scope: ClientControlQuery | None = None,
) -> PolicyExecuteResult:
    """Select confirmed local controls, extract explicit parameters, and execute in one invocation."""
    try:
        allowed = _resolve_scope(root, scope)
        selected = _choose(prompt, root, config, ctx, lm, allowed)
        loaded = _reload(root, selected)
        values, ext_call_id = _extract_parameters(prompt, loaded.merged_parameters or [], ctx, lm)
        controls = [{key: value for key, value in item.items() if key != "file"} for item in loaded.controls]
        request = PolicyExecuteRequest.model_validate(
            {"controls": controls, "parameters": values, "result_filter": result_filter}
        )
        _validate_extracted_parameters(request, ctx, ext_call_id)
        return await execute(request, ctx)
    except PolicyError as exc:
        return PolicyExecuteResult(invocation_id=ctx.invocation_id, errors=exc.errors)
    except (ValueError, TypeError, AttributeError):
        err = ErrorDetail(
            code="INVALID_CONTROL_SELECTION",
            stage="check_rule_selection",
            message="Invalid guided check response.",
        )
        return PolicyExecuteResult(invocation_id=ctx.invocation_id, errors=[err])
