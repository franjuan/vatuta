"""Client commands for local policy control operations."""

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import typer

from vatuta.llm.provider import LLMProviderManager
from vatuta.policy.agent import guided_check
from vatuta.policy.doctor import format_doctor_text, run_policy_doctor
from vatuta.policy.exit_codes import EXIT_INPUT, EXIT_OK, EXIT_RUNTIME, exit_code_for
from vatuta.policy.files import query_controls, save_controls
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.models.client_control_query import ClientControlQuery
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.policy_create_request import PolicyCreateRequest
from vatuta.policy.models.policy_create_result import PolicyCreateResult
from vatuta.policy.models.policy_execute_request import PolicyExecuteRequest
from vatuta.policy.models.policy_execute_result import PolicyExecuteResult
from vatuta.policy.policy_error import PolicyError
from vatuta.policy.service import PolicyService
from vatuta.policy.sources_catalog import collect_policy_sources, format_sources_text
from vatuta.policy.trace_views import TraceOperation, format_trace_text, load_trace_view
from vatuta.utils.paths import resolve_controls_directory, resolve_trace_directory

app = typer.Typer(help="Create, search, and execute policy controls.")


def _stage_context_label(stage_input: Any) -> str:
    if not isinstance(stage_input, dict):
        return ""
    parts = [f"{k}={stage_input[k]}" for k in ("control_id", "query", "retry") if k in stage_input]
    return f" ({', '.join(parts)})" if parts else ""


def _stderr_stage_progress(_ctx: InvocationContext, stage: Any, event: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    label = _stage_context_label(stage.input)
    if event == "start":
        typer.echo(f"[{timestamp}] -> {stage.name}{label}", err=True)
        return
    typer.echo(f"[{timestamp}] <- {stage.name}{label}: {stage.status} ({stage.duration_ms:.0f}ms)", err=True)


_READ_ONLY_COMMANDS = frozenset({"query", "trace", "sources", "doctor"})


@app.callback()
def policy_context(ctx: typer.Context) -> None:
    """Allocate the invocation before command-specific argument validation."""
    if ctx.invoked_subcommand in _READ_ONLY_COMMANDS:
        if ctx.invoked_subcommand == "query":
            invocation = InvocationContext(operation="execution", on_stage_change=_stderr_stage_progress)
            ctx.meta["policy_invocation"] = invocation
            typer.echo(f"Policy invocation: {invocation.invocation_id}", err=True)
        return
    invocation = InvocationContext(
        operation="construction" if ctx.invoked_subcommand == "create" else "execution",
        on_stage_change=_stderr_stage_progress,
    )
    ctx.meta["policy_invocation"] = invocation


def _service(ctx: typer.Context) -> PolicyService:
    config = ctx.obj.config
    provider: Optional[LLMProviderManager] = None
    validated: set[str] = set()

    def model(role: str) -> object:
        nonlocal provider
        if not config.llm_backends:
            raise ValueError("LLM configuration ('llm_backends:' section) is required for this command.")
        backend = config.resolve_policy_backend(role)
        if backend is None:
            raise ValueError(
                f"Unable to select an LLM backend for policy role '{role}'. "
                f"Set 'policy.{role}_backend' when multiple 'llm_backends' are configured."
            )
        if provider is None:
            provider = LLMProviderManager(config.llm_backends)
        if backend not in validated:
            provider.validate_backends(backend, diagnostics_logger=logging.getLogger("vatuta.policy.provider"))
            validated.add(backend)
        return provider.get_dspy_lm(backend, role=role, diagnostics_logger=logging.getLogger("vatuta.policy.provider"))

    resolved_trace = resolve_trace_directory(
        explicit=ctx.meta.get("trace_dir"),
        configured=config.policy.trace_directory,
        config_path=getattr(ctx.obj, "config_path", None),
    )
    effective_policy = config.policy.model_copy(update={"trace_directory": str(resolved_trace)})
    service = PolicyService(effective_policy, config.mcp_servers, model)
    invocation = ctx.meta.get("policy_invocation")
    if isinstance(invocation, InvocationContext):
        service.attach_trace_writer(invocation)
    return service


def _controls_root(ctx: typer.Context, explicit: Optional[Path]) -> Path:
    return resolve_controls_directory(
        explicit=explicit,
        configured=ctx.obj.config.policy.controls_directory,
        config_path=getattr(ctx.obj, "config_path", None),
    )


@app.command("create")
def create(
    ctx: typer.Context,
    policy_text: Optional[str] = typer.Option(None, "--policy-text"),
    policy_file: Optional[Path] = typer.Option(None, "--policy-file"),
    policy_id: Optional[str] = typer.Option(None, "--policy-id"),
    construction_context: str = typer.Option("", "--construction-context"),
    tags: Optional[list[str]] = typer.Option(None, "--tag"),
    trial_attempts: Optional[int] = typer.Option(None, "--trial-attempts"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
    trace_dir: Optional[Path] = typer.Option(None, "--trace-dir"),
    output_format: str = typer.Option("json", "--format"),
) -> None:
    """Construct and save individual policy controls."""
    ctx.meta["trace_dir"] = trace_dir
    invocation: InvocationContext = ctx.meta["policy_invocation"]
    service = _service(ctx)
    try:
        if (policy_text is None) == (policy_file is None):
            raise ValueError("Provide exactly one of --policy-text or --policy-file.")
        if policy_file is not None:
            if policy_file.suffix.lower() not in {".md", ".txt"}:
                raise ValueError("Policy file must be Markdown or plain text.")
            policy_text = policy_file.read_text(encoding="utf-8")
        request = PolicyCreateRequest(
            policy_text=policy_text or "",
            policy_id=policy_id,
            construction_context=construction_context,
            tags=tags or [],
            trial_attempts=trial_attempts,
        )
        if output_format not in {"json", "text"}:
            raise ValueError("Format must be json or text.")
        target_dir = _controls_root(ctx, output_dir)
    except (ValueError, OSError, UnicodeError) as exc:
        result = service.finalize_pre_creation(
            invocation, [ErrorDetail(code="INVALID_POLICY_INPUT", stage="input", message=str(exc))]
        )
        typer.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False))
        raise typer.Exit(code=exit_code_for(result.errors)) from None
    result = asyncio.run(service.create(request, invocation))
    if not result.errors:
        try:
            save_controls(result.controls, target_dir)
        except PolicyError as exc:
            result = PolicyCreateResult(invocation_id=result.invocation_id, errors=exc.errors)
    typer.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False))
    raise typer.Exit(code=exit_code_for(result.errors))


@app.command("execute")
def execute(
    ctx: typer.Context,
    controls_dir: Optional[Path] = typer.Option(None, "--controls-dir"),
    trace_dir: Optional[Path] = typer.Option(None, "--trace-dir"),
    control: Optional[list[str]] = typer.Option(None, "--control"),
    ids: Optional[list[str]] = typer.Option(None, "--id"),
    glob: Optional[str] = typer.Option(None, "--glob"),
    tags: Optional[list[str]] = typer.Option(None, "--tag"),
    policy_ids: Optional[list[str]] = typer.Option(None, "--policy-id"),
    rule_ids: Optional[list[str]] = typer.Option(None, "--rule-id"),
    mode: Optional[str] = typer.Option(None, "--mode"),
    server: Optional[str] = typer.Option(None, "--server"),
    tool: Optional[str] = typer.Option(None, "--tool"),
    parameter: Optional[list[str]] = typer.Option(None, "--parameter"),
    text: Optional[str] = typer.Option(None, "--text"),
    parameters: str = typer.Option("{}", "--parameters"),
    result_filter: str = typer.Option("violations", "--result-filter"),
    output_format: str = typer.Option("json", "--format"),
) -> None:
    """Load selected controls and execute them with explicit JSON parameters."""
    ctx.meta["trace_dir"] = trace_dir
    invocation: InvocationContext = ctx.meta["policy_invocation"]
    service = _service(ctx)
    executed = False
    try:
        payload = Path(parameters[1:]).read_text(encoding="utf-8") if parameters.startswith("@") else parameters
        values = json.loads(payload)
        if not isinstance(values, dict) or output_format not in {"json", "text"}:
            raise ValueError("Parameters must be a JSON object and format must be json or text.")
        query_data = {
            "files": control,
            "ids": ids,
            "glob": glob,
            "tags": tags,
            "policy_ids": policy_ids,
            "rule_ids": rule_ids,
            "evaluation_mode": mode,
            "evidence_server": server,
            "evidence_tool": tool,
            "parameter_names": parameter,
            "text_query": text,
            "projection": ["full"],
        }
        selected = query_controls(
            _controls_root(ctx, controls_dir),
            ClientControlQuery.model_validate(query_data),
        )
        if selected.errors:
            result = PolicyExecuteResult(invocation_id=invocation.invocation_id, errors=selected.errors)
        else:
            controls = [{key: value for key, value in item.items() if key != "file"} for item in selected.controls]
            request = PolicyExecuteRequest.model_validate(
                {"controls": controls, "parameters": values, "result_filter": result_filter}
            )
            result = asyncio.run(service.execute(request, invocation))
            executed = True
    except (ValueError, OSError, UnicodeError):
        result = PolicyExecuteResult(
            invocation_id=invocation.invocation_id,
            errors=[
                ErrorDetail(code="INVALID_REQUEST", stage="input", message="Invalid execution options or parameters.")
            ],
        )
    if not executed:
        result = service.finalize_pre_execution(invocation, result.errors)
    typer.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False))
    control_errors = [error for control_result in result.results for error in control_result.errors]
    raise typer.Exit(code=exit_code_for(result.errors, control_errors))


@app.command("check")
def check(
    ctx: typer.Context,
    prompt: str = typer.Argument(...),
    controls_dir: Optional[Path] = typer.Option(None, "--controls-dir"),
    trace_dir: Optional[Path] = typer.Option(None, "--trace-dir"),
    control: Optional[list[str]] = typer.Option(None, "--control"),
    ids: Optional[list[str]] = typer.Option(None, "--id"),
    glob: Optional[str] = typer.Option(None, "--glob"),
    tags: Optional[list[str]] = typer.Option(None, "--tag"),
    policy_ids: Optional[list[str]] = typer.Option(None, "--policy-id"),
    rule_ids: Optional[list[str]] = typer.Option(None, "--rule-id"),
    mode: Optional[str] = typer.Option(None, "--mode"),
    server: Optional[str] = typer.Option(None, "--server"),
    tool: Optional[str] = typer.Option(None, "--tool"),
    parameter: Optional[list[str]] = typer.Option(None, "--parameter"),
    text: Optional[str] = typer.Option(None, "--text"),
    result_filter: str = typer.Option("violations", "--result-filter"),
    output_format: str = typer.Option("json", "--format"),
) -> None:
    """Use a bounded guided selection to check applicable local controls."""
    ctx.meta["trace_dir"] = trace_dir
    invocation: InvocationContext = ctx.meta["policy_invocation"]
    service = _service(ctx)
    executed = False

    async def run_execution(request: PolicyExecuteRequest, context: InvocationContext) -> PolicyExecuteResult:
        nonlocal executed
        executed = True
        return await service.execute(request, context)

    try:
        if not prompt.strip() or output_format not in {"json", "text"} or result_filter not in {"all", "violations"}:
            raise ValueError("Invalid guided check options.")
        filters = {
            "files": control,
            "ids": ids,
            "glob": glob,
            "tags": tags,
            "policy_ids": policy_ids,
            "rule_ids": rule_ids,
            "evaluation_mode": mode,
            "evidence_server": server,
            "evidence_tool": tool,
            "parameter_names": parameter,
            "text_query": text,
        }
        scope = ClientControlQuery.model_validate(filters) if any(filters.values()) else None
        lm = service._lm("evaluation")
        result = asyncio.run(
            guided_check(
                prompt,
                _controls_root(ctx, controls_dir),
                ctx.obj.config.policy,
                invocation,
                lm,
                run_execution,
                result_filter,
                scope,
            )
        )
    except Exception:
        result = PolicyExecuteResult(
            invocation_id=invocation.invocation_id,
            errors=[ErrorDetail(code="INVALID_REQUEST", stage="input", message="Guided check could not start.")],
        )
    if not executed:
        result = service.finalize_pre_execution(invocation, result.errors)
    typer.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False))
    control_errors = [error for control_result in result.results for error in control_result.errors]
    raise typer.Exit(code=exit_code_for(result.errors, control_errors))


@app.command("query")
def query(
    ctx: typer.Context,
    controls_dir: Optional[Path] = typer.Option(None, "--controls-dir"),
    control: Optional[list[str]] = typer.Option(None, "--control"),
    ids: Optional[list[str]] = typer.Option(None, "--id"),
    glob: Optional[str] = typer.Option(None, "--glob"),
    tags: Optional[list[str]] = typer.Option(None, "--tag"),
    policy_ids: Optional[list[str]] = typer.Option(None, "--policy-id"),
    rule_ids: Optional[list[str]] = typer.Option(None, "--rule-id"),
    mode: Optional[str] = typer.Option(None, "--mode"),
    server: Optional[str] = typer.Option(None, "--server"),
    tool: Optional[str] = typer.Option(None, "--tool"),
    parameter: Optional[list[str]] = typer.Option(None, "--parameter"),
    text: Optional[str] = typer.Option(None, "--text"),
    projection: Optional[list[str]] = typer.Option(None, "--projection"),
    include_merged: bool = typer.Option(True, "--include-merged-parameters/--no-merged-parameters"),
    output_format: str = typer.Option("json", "--format"),
) -> None:
    """Search locally stored controls without starting an LLM or MCP server."""
    data = {
        "files": control,
        "ids": ids,
        "glob": glob,
        "tags": tags,
        "policy_ids": policy_ids,
        "rule_ids": rule_ids,
        "evaluation_mode": mode,
        "evidence_server": server,
        "evidence_tool": tool,
        "parameter_names": parameter,
        "text_query": text,
        "include_merged_parameters": include_merged,
    }
    if projection is not None:
        data["projection"] = projection
    try:
        if output_format not in {"json", "text"}:
            raise ValueError("Invalid output format.")
        request = ClientControlQuery.model_validate(data)
        root = _controls_root(ctx, controls_dir)
    except ValueError as exc:
        typer.echo(
            json.dumps(
                {
                    "controls": [],
                    "errors": [{"code": "INVALID_REQUEST", "stage": "query", "message": str(exc)}],
                }
            )
        )
        raise typer.Exit(code=2) from None
    result = query_controls(root, request)
    typer.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False))
    raise typer.Exit(code=exit_code_for(result.errors))


def _resolve_cli_trace_dir(ctx: typer.Context, explicit: Optional[Path]) -> Path:
    return resolve_trace_directory(
        explicit=explicit,
        configured=ctx.obj.config.policy.trace_directory,
        config_path=getattr(ctx.obj, "config_path", None),
    )


@app.command("trace")
def trace(
    ctx: typer.Context,
    target: str = typer.Argument(..., help="Invocation ID or canonical vatuta://traces/policy/... URI."),
    operation: Optional[str] = typer.Option(None, "--operation", help="Disambiguate execution or construction."),
    stage: Optional[str] = typer.Option(None, "--stage", help="Return sanitized detail for one stage name."),
    full: bool = typer.Option(False, "--full", help="Return the literal sanitized InvocationTrace JSON."),
    trace_dir: Optional[Path] = typer.Option(None, "--trace-dir"),
    output_format: str = typer.Option("json", "--format"),
) -> None:
    """Read a sanitized policy invocation trace, returning a compact summary by default."""
    if output_format not in {"json", "text"} or operation not in {None, "execution", "construction"}:
        err = ErrorDetail(code="INVALID_REQUEST", stage="trace", message="Invalid --format or --operation value.")
        typer.echo(json.dumps({"errors": [err.model_dump(mode="json")]}, ensure_ascii=False))
        raise typer.Exit(code=EXIT_INPUT)
    resolved_dir = _resolve_cli_trace_dir(ctx, trace_dir)
    op_literal: Optional[TraceOperation] = operation  # type: ignore[assignment]
    view, errors = load_trace_view(str(resolved_dir), target, operation=op_literal, stage_name=stage, full=full)
    if output_format == "text":
        typer.echo(format_trace_text(view))
    else:
        typer.echo(json.dumps(view.model_dump(mode="json"), ensure_ascii=False))
    if errors:
        code = EXIT_RUNTIME if any(e.code == "TRACE_NOT_FOUND" for e in errors) else EXIT_INPUT
        raise typer.Exit(code=code)
    raise typer.Exit(code=EXIT_OK)


@app.command("sources")
def sources(
    ctx: typer.Context,
    controls_dir: Optional[Path] = typer.Option(None, "--controls-dir"),
    server: Optional[str] = typer.Option(None, "--server", help="Inspect only one configured MCP server."),
    probe: bool = typer.Option(False, "--probe", help="Connect live to ready MCP servers and list tool schemas."),
    output_format: str = typer.Option("json", "--format"),
) -> None:
    """List configured policy evidence MCP servers, safeguards, and optional live tool schemas."""
    if output_format not in {"json", "text"}:
        err = ErrorDetail(code="INVALID_REQUEST", stage="sources", message="Format must be json or text.")
        typer.echo(json.dumps({"errors": [err.model_dump(mode="json")]}, ensure_ascii=False))
        raise typer.Exit(code=EXIT_INPUT)
    root = _controls_root(ctx, controls_dir)
    result = asyncio.run(
        collect_policy_sources(
            ctx.obj.config.policy,
            ctx.obj.config.mcp_servers,
            root,
            probe=probe,
            server_filter=server,
        )
    )
    if output_format == "text":
        typer.echo(format_sources_text(result))
    else:
        typer.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False))
    raise typer.Exit(code=exit_code_for(result.errors))


@app.command("doctor")
def doctor(
    ctx: typer.Context,
    controls_dir: Optional[Path] = typer.Option(None, "--controls-dir"),
    trace_dir: Optional[Path] = typer.Option(None, "--trace-dir"),
    live: bool = typer.Option(False, "--live", help="Also probe ready MCP servers and instantiate DSPy LMs."),
    output_format: str = typer.Option("json", "--format"),
) -> None:
    """Run offline (or --live) readiness checks for policy config, storage, LLMs, and MCP servers."""
    if output_format not in {"json", "text"}:
        err = ErrorDetail(code="INVALID_REQUEST", stage="doctor", message="Format must be json or text.")
        typer.echo(json.dumps({"errors": [err.model_dump(mode="json")]}, ensure_ascii=False))
        raise typer.Exit(code=EXIT_INPUT)
    root = _controls_root(ctx, controls_dir)
    resolved_trace = _resolve_cli_trace_dir(ctx, trace_dir)
    result = asyncio.run(
        run_policy_doctor(
            ctx.obj.config,
            controls_dir=root,
            trace_dir=resolved_trace,
            config_path=getattr(ctx.obj, "config_path", None),
            live=live,
        )
    )
    if output_format == "text":
        typer.echo(format_doctor_text(result))
    else:
        typer.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False))
    raise typer.Exit(code=EXIT_RUNTIME if result.status == "error" else EXIT_OK)
