"""Token-efficient summary, stage filtering, and URI resolution for policy invocation traces."""

import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.invocation_trace import InvocationTrace
from vatuta.policy.models.trace_stage import TraceStage
from vatuta.policy.models.trace_stage_result import TraceStageResult
from vatuta.policy.models.trace_stage_summary import TraceStageSummary
from vatuta.policy.models.trace_summary_result import TraceSummaryResult
from vatuta.policy.trace import read_trace, redact_text, trace_uri
from vatuta.policy.trace_resource_error import TraceResourceError

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$")
_SAFE_CONTEXT_KEYS = ("control_id", "rule_id", "query", "retry", "server", "tool")
TraceOperation = Literal["construction", "execution"]


def _resolve_uri_target(target: str, operation: Optional[TraceOperation]) -> tuple[str, Optional[ErrorDetail]]:
    expected_prefix = f"vatuta://traces/policy/{operation}/" if operation else "vatuta://traces/policy/"
    if operation and not target.startswith(expected_prefix):
        return (
            "",
            ErrorDetail(
                code="INVALID_REQUEST",
                stage="trace",
                message=f"Trace URI does not match --operation '{operation}'.",
            ),
        )
    return target, None


def _detect_operation(root: Path, invocation_id: str) -> tuple[Optional[TraceOperation], Optional[ErrorDetail]]:
    has_exec = (root / "execution" / invocation_id / "trace.json").is_file()
    has_const = (root / "construction" / invocation_id / "trace.json").is_file()
    if has_exec and has_const:
        return (
            None,
            ErrorDetail(
                code="INVALID_REQUEST",
                stage="trace",
                message="Invocation ID exists in both execution and construction; specify --operation.",
            ),
        )
    if has_exec:
        return "execution", None
    if has_const:
        return "construction", None
    return (
        None,
        ErrorDetail(
            code="TRACE_NOT_FOUND",
            stage="trace",
            message=f"Trace not found for invocation '{redact_text(invocation_id)}'.",
        ),
    )


def resolve_trace_target(
    trace_dir: str,
    target: str,
    operation: Optional[TraceOperation] = None,
) -> tuple[str, Optional[ErrorDetail]]:
    """Resolve an `<invocation_id>` or `vatuta://` URI to a canonical trace URI.

    Args:
        trace_dir (str): Resolved policy trace directory.
        target (str): Either a bare invocation ID or a full `vatuta://traces/policy/...` URI.
        operation (Optional[TraceOperation]): Optional explicit trace operation filter.

    Returns:
        tuple[str, Optional[ErrorDetail]]: Canonical URI and optional resolution error.
    """
    cleaned = target.strip()
    if cleaned.startswith("vatuta://"):
        return _resolve_uri_target(cleaned, operation)
    if not _ID_PATTERN.fullmatch(cleaned):
        return (
            "",
            ErrorDetail(
                code="INVALID_REQUEST",
                stage="trace",
                message=f"Invalid trace invocation ID or URI: '{redact_text(cleaned)}'.",
            ),
        )
    if operation is not None:
        return trace_uri(operation, cleaned), None
    detected, err = _detect_operation(Path(trace_dir), cleaned)
    if err is not None or detected is None:
        return "", err
    return trace_uri(detected, cleaned), None


def _extract_stage_context(stage_input: Any) -> Optional[dict[str, Any]]:
    if not isinstance(stage_input, dict):
        return None
    extracted = {key: stage_input[key] for key in _SAFE_CONTEXT_KEYS if key in stage_input}
    return extracted or None


def _summarize_stage(stage: TraceStage) -> TraceStageSummary:
    return TraceStageSummary(
        name=stage.name,
        status=stage.status,
        duration_ms=round(stage.duration_ms, 2),
        llm_call_count=len(stage.llm_calls),
        context=_extract_stage_context(stage.input),
        errors=stage.errors,
    )


def summarize_trace(trace: InvocationTrace, uri: str) -> TraceSummaryResult:
    """Build a compact summary of a sanitized `InvocationTrace`.

    Args:
        trace (InvocationTrace): Full sanitized trace.
        uri (str): Canonical trace URI.

    Returns:
        TraceSummaryResult: Stage-by-stage timing, LLM count, and error summary.
    """
    summaries = [_summarize_stage(stage) for stage in trace.stages]
    return TraceSummaryResult(
        invocation_id=trace.invocation_id,
        operation=trace.operation,
        uri=uri,
        created_at=trace.created_at,
        stage_count=len(summaries),
        error_count=sum(len(stage.errors) for stage in trace.stages),
        total_llm_calls=sum(len(stage.llm_calls) for stage in trace.stages),
        stages=summaries,
    )


def filter_trace_stages(trace: InvocationTrace, uri: str, stage_name: str) -> TraceStageResult:
    """Project matching stages by name from a sanitized `InvocationTrace`.

    Args:
        trace (InvocationTrace): Full sanitized trace.
        uri (str): Canonical trace URI.
        stage_name (str): Exact stage name to retain.

    Returns:
        TraceStageResult: Matching stage records or an `INVALID_REQUEST` error listing valid stage names.
    """
    matched = [stage for stage in trace.stages if stage.name == stage_name]
    errors: list[ErrorDetail] = []
    if not matched:
        available = sorted({stage.name for stage in trace.stages})
        errors.append(
            ErrorDetail(
                code="INVALID_REQUEST",
                stage="trace",
                message=f"Stage '{redact_text(stage_name)}' not found; available stages: {available}.",
            )
        )
    return TraceStageResult(
        invocation_id=trace.invocation_id,
        operation=trace.operation,
        uri=uri,
        created_at=trace.created_at,
        stage_filter=stage_name,
        stages=matched,
        errors=errors,
    )


def load_trace_view(
    trace_dir: str,
    target: str,
    operation: Optional[TraceOperation] = None,
    stage_name: Optional[str] = None,
    full: bool = False,
) -> tuple[TraceSummaryResult | TraceStageResult | InvocationTrace, list[ErrorDetail]]:
    """Resolve and load a summary, stage-filtered, or full sanitized trace view.

    Args:
        trace_dir (str): Resolved trace directory path.
        target (str): Invocation ID or canonical trace URI.
        operation (Optional[TraceOperation]): Optional operation disambiguator.
        stage_name (Optional[str]): Optional stage name filter.
        full (bool): Return the full `InvocationTrace` when true.

    Returns:
        tuple[TraceSummaryResult | TraceStageResult | InvocationTrace, list[ErrorDetail]]: View and errors.
    """
    if full and stage_name:
        conflict_err = ErrorDetail(code="INVALID_REQUEST", stage="trace", message="Cannot combine --full and --stage.")
        return TraceSummaryResult(invocation_id=redact_text(target.strip()), errors=[conflict_err]), [conflict_err]
    uri, err = resolve_trace_target(trace_dir, target, operation)
    if err is not None:
        return TraceSummaryResult(invocation_id=redact_text(target.strip()), errors=[err]), [err]
    try:
        trace = read_trace(trace_dir, uri)
    except TraceResourceError as exc:
        msg = str(exc)
        code = "TRACE_NOT_FOUND" if "not found" in msg.lower() else "INVALID_REQUEST"
        read_err = ErrorDetail(code=code, stage="trace", message=msg)
        return TraceSummaryResult(invocation_id=redact_text(target.strip()), errors=[read_err]), [read_err]
    if full:
        return trace, []
    if stage_name:
        filtered = filter_trace_stages(trace, uri, stage_name)
        return filtered, filtered.errors
    return summarize_trace(trace, uri), []


def format_trace_text(view: TraceSummaryResult | TraceStageResult | InvocationTrace) -> str:
    """Render a trace view in concise plain text for terminal inspection."""
    if isinstance(view, TraceSummaryResult):
        if view.errors:
            return "\n".join(f"[{err.code}] {err.message}" for err in view.errors)
        header = (
            f"Trace {view.invocation_id} ({view.operation}) | stages={view.stage_count} "
            f"llm_calls={view.total_llm_calls} errors={view.error_count}"
        )
        lines = [header]
        for stg in view.stages:
            ctx = f" {stg.context}" if stg.context else ""
            lines.append(
                f"  - {stg.name}{ctx}: {stg.status} ({stg.duration_ms:.1f}ms, llm={stg.llm_call_count}, "
                f"errors={len(stg.errors)})"
            )
        return "\n".join(lines)
    return json.dumps(view.model_dump(mode="json"), indent=2, ensure_ascii=False)
