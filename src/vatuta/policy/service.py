"""Stateless `PolicyService`: `create`, `execute`, and `read_trace` (MCP-ready, no rule files)."""

import logging
from collections.abc import Mapping
from typing import Any, Callable, Optional

from vatuta.mcp.config import MCPServerConfig
from vatuta.mcp.server import MCPServer
from vatuta.policy.config import PolicyConfig
from vatuta.policy.creation import create_controls
from vatuta.policy.evidence import EvidenceCollector
from vatuta.policy.execution import execute_controls
from vatuta.policy.invocation_context import InvocationContext
from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.invocation_trace import InvocationTrace
from vatuta.policy.models.policy_create_request import PolicyCreateRequest
from vatuta.policy.models.policy_create_result import PolicyCreateResult
from vatuta.policy.models.policy_execute_request import PolicyExecuteRequest
from vatuta.policy.models.policy_execute_result import PolicyExecuteResult
from vatuta.policy.trace import read_trace, redact_text, write_trace
from vatuta.utils.paths import resolve_trace_directory

logger = logging.getLogger(__name__)

LmProvider = Callable[[str], Any]


def _trace_failure(exc: Exception) -> ErrorDetail:
    return ErrorDetail(
        code="TRACE_WRITE_FAILED", stage="trace", message=f"Trace could not be written: {redact_text(str(exc))}"
    )


def _record_errors(ctx: InvocationContext, name: str, errors: list[ErrorDetail]) -> None:
    if errors:
        with ctx.stage(name) as stage:
            stage.errors = [error.model_dump(mode="json") for error in errors]


class PolicyService:
    """Creates controls from policy text and executes inline controls; manages no YAML files or directories."""

    def __init__(
        self,
        config: PolicyConfig,
        mcp_servers: Mapping[str, MCPServerConfig],
        lm_provider: Optional[LmProvider] = None,
        server_factory: Callable[[Any], Any] = MCPServer,
    ) -> None:
        """Initialize the service.

        Args:
            config (PolicyConfig): Policy settings.
            mcp_servers (Mapping[str, MCPServerConfig]): Configured MCP servers.
            lm_provider (Optional[LmProvider]): Returns a DSPy LM for role `"creation"` or `"evaluation"`.
            server_factory (Callable[[Any], Any]): MCP server constructor (replaced in tests).
        """
        self._config = config
        self._servers = mcp_servers
        self._lm_provider = lm_provider
        self._server_factory = server_factory
        self._trace_listener = self._make_trace_listener()

    def _trace_dir(self) -> str:
        return self._config.trace_directory or str(resolve_trace_directory())

    def _make_trace_listener(self) -> Callable[[InvocationContext, Any, str], None]:
        def _flush(ctx: InvocationContext, _stage: Any, _event: str) -> None:
            try:
                write_trace(self._trace_dir(), ctx)
            except (OSError, ValueError):
                logger.debug("Incremental trace flush skipped for invocation %s", ctx.invocation_id)

        return _flush

    def attach_trace_writer(self, ctx: InvocationContext) -> None:
        """Attach incremental trace persistence and DSPy/trace settings to an invocation context."""
        ctx.redact_prompt_samples = self._config.redact_prompt_samples
        ctx.compiled_prompts_dir = self._config.compiled_prompts_dir
        ctx.capture_eval_dir = self._config.capture_eval_dir
        ctx.add_stage_listener(self._trace_listener)

    def _collector(self) -> EvidenceCollector:
        return EvidenceCollector(self._config, self._servers, self._server_factory)

    def _lm(self, role: str) -> Any:
        if self._lm_provider is None:
            raise RuntimeError("No LLM provider is configured for policy operations that need a model.")
        return self._lm_provider(role)

    def _persist(self, ctx: InvocationContext) -> Optional[ErrorDetail]:
        try:
            write_trace(self._trace_dir(), ctx)
        except (OSError, ValueError) as exc:
            logger.error("Trace write failed for invocation %s", ctx.invocation_id)
            return _trace_failure(exc)
        return None

    async def create(self, request: PolicyCreateRequest, ctx: Optional[InvocationContext] = None) -> PolicyCreateResult:
        """Create verified controls from policy text; the trace is saved before controls are released.

        Args:
            request (PolicyCreateRequest): Policy text, context, tags, and trial attempts.
            ctx (Optional[InvocationContext]): Caller context; a construction context is allocated when omitted.

        Returns:
            PolicyCreateResult: Complete controls, or `controls: []` with errors on any failure.
        """
        ctx = ctx or InvocationContext(operation="construction")
        ctx.operation = "construction"
        self.attach_trace_writer(ctx)
        try:
            result = await create_controls(
                request, ctx, self._config, self._collector, self._lm("creation"), self._servers
            )
        except Exception:
            result = PolicyCreateResult(
                invocation_id=ctx.invocation_id,
                errors=[
                    ErrorDetail(
                        code="CREATION_FAILED", stage="construction", message="Control creation could not start."
                    )
                ],
            )
        _record_errors(ctx, "construction_result", result.errors)
        failure = self._persist(ctx)
        if failure is None:
            return result
        return PolicyCreateResult(invocation_id=ctx.invocation_id, controls=[], errors=[*result.errors, failure])

    async def execute(
        self, request: PolicyExecuteRequest, ctx: Optional[InvocationContext] = None
    ) -> PolicyExecuteResult:
        """Execute inline controls with explicit parameters.

        Args:
            request (PolicyExecuteRequest): Inline controls, parameters, and result filter.
            ctx (Optional[InvocationContext]): Caller context (guided checks share theirs).

        Returns:
            PolicyExecuteResult: Per-control results; results survive a trace write failure.
        """
        ctx = ctx or InvocationContext(operation="execution")
        ctx.operation = "execution"
        self.attach_trace_writer(ctx)
        async with self._collector() as collector:
            result = await execute_controls(request, ctx, collector, lambda: self._lm("evaluation"))
        _record_errors(ctx, "execution_result", result.errors)
        failure = self._persist(ctx)
        return result if failure is None else result.model_copy(update={"errors": [*result.errors, failure]})

    def finalize_pre_execution(self, ctx: InvocationContext, errors: list[ErrorDetail]) -> PolicyExecuteResult:
        """Persist the pre-execution trace of a failed guided check and build its result.

        Args:
            ctx (InvocationContext): The guided check context.
            errors (list[ErrorDetail]): Selection or extraction errors.

        Returns:
            PolicyExecuteResult: Same invocation ID, `results: []`, the errors, and `TRACE_WRITE_FAILED` if needed.
        """
        ctx.operation = "execution"
        _record_errors(ctx, "pre_execution", errors)
        failure = self._persist(ctx)
        all_errors = [*errors, failure] if failure else list(errors)
        return PolicyExecuteResult(invocation_id=ctx.invocation_id, results=[], errors=all_errors)

    def finalize_pre_creation(self, ctx: InvocationContext, errors: list[ErrorDetail]) -> PolicyCreateResult:
        """Persist an input failure before creation starts, preserving all diagnostics."""
        ctx.operation = "construction"
        _record_errors(ctx, "pre_creation", errors)
        failure = self._persist(ctx)
        return PolicyCreateResult(invocation_id=ctx.invocation_id, errors=[*errors, failure] if failure else errors)

    def read_trace(self, uri: str) -> InvocationTrace:
        """Read a sanitized trace by URI.

        Args:
            uri (str): `vatuta://traces/policy/{construction|execution}/{invocation_id}`.

        Returns:
            InvocationTrace: The sanitized trace.

        Raises:
            TraceResourceError: For a missing, malformed, or escaping URI.
        """
        return read_trace(self._trace_dir(), uri)
